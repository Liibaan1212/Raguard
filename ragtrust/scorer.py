"""Offline trust scoring for RAG outputs.

Two questions are answered without any network or LLM call:

1. Retrieval  - are the retrieved chunks actually relevant to the query?
2. Grounding  - is every claim in the answer supported by those chunks?

The result is a 0-1 trust score, a PASS / REVIEW / BLOCK verdict, and
claim-level evidence so a human (or a pipeline) can see *why*.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from itertools import chain
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import text as T

Embedder = Callable[[List[str]], List[List[float]]]


# --------------------------------------------------------------------------- config / results
@dataclass
class Config:
    pass_threshold: float = 0.70       # trust >= this -> PASS
    review_threshold: float = 0.45     # trust >= this -> REVIEW, else BLOCK
    relevant_chunk_min: float = 0.30   # chunk relevance below this = irrelevant
    support_ok: float = 0.60           # claim score >= this -> supported
    support_min: float = 0.35          # claim score <  this -> unsupported
    max_unsupported_fraction: float = 0.25  # above this a PASS is downgraded
    w_grounded: float = 0.55
    w_retrieval: float = 0.30
    w_answer: float = 0.15
    emb_floor: float = 0.30            # cosine below this counts as 0 when an embedder is used
    min_background_docs: int = 20      # below this, term weights use a length heuristic


@dataclass
class Flag:
    code: str
    severity: str  # "high" | "medium" | "info"
    message: str


@dataclass
class ChunkResult:
    id: str
    relevance: float
    relevant: bool
    preview: str


@dataclass
class ClaimResult:
    text: str
    score: float
    status: str  # supported | weak | unsupported
    best_chunk: Optional[str]
    evidence: str
    flags: List[str] = field(default_factory=list)
    missing_numbers: List[str] = field(default_factory=list)
    missing_entities: List[str] = field(default_factory=list)
    best_index: Optional[int] = None


@dataclass
class TrustReport:
    trust: float
    verdict: str
    groundedness: float
    retrieval: float
    answer_relevance: float
    abstained: bool
    flags: List[Flag]
    claims: List[ClaimResult]
    chunks: List[ChunkResult]
    missing_query_terms: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def codes(self) -> List[str]:
        return [f.code for f in self.flags]

    def unsupported_claims(self) -> List[ClaimResult]:
        return [c for c in self.claims if c.status == "unsupported"]

    def summary(self) -> str:
        lines = [f"{self.verdict}  trust={self.trust:.2f}  grounded={self.groundedness:.2f}  "
                 f"retrieval={self.retrieval:.2f}  answer_rel={self.answer_relevance:.2f}"]
        for f in self.flags:
            lines.append(f"  [{f.severity:<6}] {f.code}: {f.message}")
        for c in self.claims:
            if c.status != "supported":
                lines.append(f"  - {c.status.upper()} ({c.score:.2f}): {c.text}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- input normalisation
@dataclass
class Chunk:
    id: str
    text: str


def normalize_chunks(chunks: Optional[Sequence[Any]]) -> List[Chunk]:
    """Accept str, dict (text/content/page_content + optional id), or LangChain/LlamaIndex-like objects."""
    out: List[Chunk] = []
    for i, c in enumerate(chunks or []):
        cid, txt = str(i + 1), ""
        if isinstance(c, str):
            txt = c
        elif isinstance(c, dict):
            txt = c.get("text") or c.get("content") or c.get("page_content") or ""
            cid = str(c.get("id", cid))
        else:
            txt = getattr(c, "page_content", None) or getattr(c, "text", None) or getattr(c, "content", None) or str(c)
            meta = getattr(c, "metadata", None) or {}
            cid = str(getattr(c, "id", None) or (meta.get("id") if isinstance(meta, dict) else None) or cid)
        out.append(Chunk(cid, str(txt)))
    return out


# --------------------------------------------------------------------------- index helpers
class _TokIndex:
    """Exact + 6-char-prefix lookup, so 'employee' ~ 'employment' counts partially."""

    def __init__(self, toks: Iterable[str]):
        self.exact = set(toks)
        self.prefix = {t[:6] for t in self.exact if len(t) >= 7 and not t[0].isdigit()}

    def hit(self, t: str) -> float:
        if t in self.exact:
            return 1.0
        if len(t) >= 7 and not t[0].isdigit() and t[:6] in self.prefix:
            return 0.6
        return 0.0

    def recall(self, toks: Sequence[str], w: Callable[[str], float]) -> float:
        tot = sum(w(t) for t in toks)
        return 0.0 if tot == 0 else sum(w(t) * self.hit(t) for t in toks) / tot


@dataclass
class _Window:
    chunk: int
    text: str
    idx: _TokIndex
    bigrams: set
    neg: bool


class _Context:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.tokens = [T.content_tokens(c.text) for c in chunks]
        self.idx = [_TokIndex(t) for t in self.tokens]
        self.bigrams = [T.bigrams(t) for t in self.tokens]
        self.all_idx = _TokIndex(chain.from_iterable(self.tokens))
        self.numbers = set().union(*(T.numbers(c.text) for c in chunks)) if chunks else set()
        self.windows: List[_Window] = []
        for i, c in enumerate(chunks):
            sents = T.sentences(c.text) or [c.text]
            for j in range(len(sents)):
                for span in (1, 2):
                    if j + span <= len(sents):
                        txt = " ".join(sents[j:j + span])
                        toks = T.content_tokens(txt)
                        self.windows.append(_Window(i, txt, _TokIndex(toks), T.bigrams(toks), T.has_negation(txt)))


_ABSTAIN = re.compile(
    r"\b(?:i\s+(?:do\s*n['o]?t|cannot|can['o]?t|could\s*n['o]?t)\s+(?:know|find|answer|determine|say)"
    r"|(?:not|insufficient)\s+(?:enough|sufficient)?\s*(?:information|context|data)"
    r"|(?:context|documents?|sources?|passages?|provided\s+(?:text|information))\s+(?:do(?:es)?\s*n[o']?t|does\s+not|do\s+not|doesn't|don't)\s+"
    r"(?:contain|mention|provide|say|include|specify|cover|have)"
    r"|no\s+(?:relevant\s+|available\s+)?information|unable\s+to\s+(?:find|answer|determine))",
    re.I,
)
_NONCLAIM = re.compile(r"^(?:sure|certainly|of course|absolutely|great question|hope this helps|let me know|"
                       r"feel free|happy to help|thanks|thank you)\b", re.I)


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if na == 0 or nb == 0 else sum(x * y for x, y in zip(a, b)) / (na * nb)


# --------------------------------------------------------------------------- scorer
class TrustScorer:
    """Score (query, answer, retrieved chunks) triples fully offline.

    background : optional iterable of texts from your corpus; sharpens term weighting (IDF).
    embedder   : optional local callable list[str] -> list[vector] (e.g. a sentence-transformers
                 model you already have on disk). Blended 50/50 with the lexical signal.
    """

    def __init__(self, config: Optional[Config] = None, background: Optional[Iterable[str]] = None,
                 embedder: Optional[Embedder] = None):
        self.cfg = config or Config()
        self.embedder = embedder
        self._df: Dict[str, int] = {}
        self._n = 0
        for d in background or ():
            self._n += 1
            for t in set(T.content_tokens(d)):
                self._df[t] = self._df.get(t, 0) + 1

    # -- term weights
    def _w(self, t: str) -> float:
        if T.is_number(t):
            return 1.5
        if self._n >= self.cfg.min_background_docs:
            df = self._df.get(t, 0)
            idf = math.log(1 + (self._n - df + 0.5) / (df + 0.5))
            return min(max(idf, 0.3), 2.5)
        return 0.6 + min(len(t), 10) / 12

    def _emb(self, texts: List[str]) -> List[List[float]]:
        return self.embedder(texts) if self.embedder else []

    def _esim(self, a: Sequence[float], b: Sequence[float]) -> float:
        f = self.cfg.emb_floor
        return max(0.0, (_cos(a, b) - f) / (1 - f))

    # -- public API
    def score(self, query: str, answer: str, chunks: Optional[Sequence[Any]] = None) -> TrustReport:
        cfg = self.cfg
        ch = normalize_chunks(chunks)
        ctx = _Context(ch)
        f_r: List[Flag] = []
        f_g: List[Flag] = []
        f_a: List[Flag] = []

        claims, abstained = self._claims(answer, ctx)
        a_rel = self._answer_relevance(query, answer, abstained, f_a)
        # A chunk that strongly supports an on-topic answer is relevant even if wording differs from the query.
        bridge: Dict[int, float] = {}
        if not abstained:
            for c in claims:
                if c.status == "supported" and c.best_index is not None:
                    bridge[c.best_index] = max(bridge.get(c.best_index, 0.0), 0.8 * a_rel)
        retr, chunk_res, missing = self._retrieval(query, ctx, f_r, bridge)
        g = self._groundedness(claims, abstained, f_g)
        flags = f_r + f_g + f_a

        if abstained and not claims:
            trust = 0.80
            flags.append(Flag("ABSTAINED", "info", "Answer declines to answer; treated as safe."))
            for f in flags:  # declining is the right response to bad retrieval
                if f.code in ("NO_RELEVANT_CONTEXT", "EMPTY_RETRIEVAL", "PARTIAL_COVERAGE"):
                    f.severity = "info"
        else:
            trust = cfg.w_grounded * g + cfg.w_retrieval * retr + cfg.w_answer * a_rel
            if g < 0.40:
                trust = min(trust, 0.40)
            if retr < 0.25:
                trust = min(trust, 0.45)
        trust = round(max(0.0, min(1.0, trust)), 4)

        verdict = "PASS" if trust >= cfg.pass_threshold else "REVIEW" if trust >= cfg.review_threshold else "BLOCK"
        if verdict == "PASS" and any(f.severity == "high" for f in flags):
            verdict = "REVIEW"
        return TrustReport(trust, verdict, round(g, 4), round(retr, 4), round(a_rel, 4), abstained,
                           flags, claims, chunk_res, missing)

    def guard(self, query: str, answer: str, chunks: Optional[Sequence[Any]] = None,
              fallback: str = "I couldn't find a reliable answer in the available sources.",
              review_notice: Optional[str] = None) -> Tuple[str, TrustReport]:
        """Return (text safe to show, report). BLOCK -> fallback; REVIEW -> answer (+ optional notice)."""
        r = self.score(query, answer, chunks)
        if r.verdict == "BLOCK":
            return fallback, r
        if r.verdict == "REVIEW" and review_notice:
            return f"{answer}\n\n{review_notice}", r
        return answer, r

    def redact(self, answer: str, report: TrustReport) -> str:
        """Drop sentences whose claims came back unsupported."""
        bad = {c.text for c in report.unsupported_claims()}
        return " ".join(s for s in T.sentences(answer) if s not in bad)

    # -- retrieval
    def _retrieval(self, query: str, ctx: _Context, flags: List[Flag], bridge: Dict[int, float]):
        cfg = self.cfg
        if not ctx.chunks:
            flags.append(Flag("EMPTY_RETRIEVAL", "high", "No chunks were retrieved."))
            return 0.0, [], []
        qtoks = list(dict.fromkeys(T.query_tokens(query)))
        if not qtoks:
            return 0.5, [ChunkResult(c.id, 0.5, True, c.text[:80]) for c in ctx.chunks], []
        qbi = T.bigrams(T.query_tokens(query))
        qvec = cvecs = None
        if self.embedder:
            vecs = self._emb([query] + [c.text for c in ctx.chunks])
            qvec, cvecs = vecs[0], vecs[1:]

        rels: List[float] = []
        for i, c in enumerate(ctx.chunks):
            cov = ctx.idx[i].recall(qtoks, self._w)
            bi = len(qbi & ctx.bigrams[i]) / len(qbi) if qbi else cov
            rel = 0.75 * cov + 0.25 * bi
            if cvecs is not None:
                rel = 0.5 * rel + 0.5 * self._esim(qvec, cvecs[i])
            rels.append(max(rel, bridge.get(i, 0.0)))

        union = ctx.all_idx.recall(qtoks, self._w)
        missing = [t for t in qtoks if ctx.all_idx.hit(t) == 0.0]
        frac_rel = sum(r >= cfg.relevant_chunk_min for r in rels) / len(rels)
        best = max(rels)
        retr = 0.5 * best + 0.3 * union + 0.2 * frac_rel

        res = [ChunkResult(c.id, round(r, 3), r >= cfg.relevant_chunk_min, c.text[:80]) for c, r in zip(ctx.chunks, rels)]
        if best < cfg.relevant_chunk_min:
            flags.append(Flag("NO_RELEVANT_CONTEXT", "high", "No retrieved chunk is relevant to the query."))
        elif union < 0.6 and missing:
            flags.append(Flag("PARTIAL_COVERAGE", "medium", "Query terms absent from all chunks: " + ", ".join(missing)))
        n_irr = sum(not r.relevant for r in res)
        if n_irr and best >= cfg.relevant_chunk_min:
            flags.append(Flag("IRRELEVANT_CHUNKS", "info", f"{n_irr}/{len(res)} retrieved chunks look irrelevant."))
        for i in range(len(ctx.chunks)):
            for j in range(i + 1, len(ctx.chunks)):
                if T.jaccard(ctx.idx[i].exact, ctx.idx[j].exact) > 0.9:
                    flags.append(Flag("REDUNDANT_CHUNKS", "info", f"Chunks {ctx.chunks[i].id} and {ctx.chunks[j].id} are near-duplicates."))
                    return retr, res, missing
        return retr, res, missing

    # -- grounding
    def _claims(self, answer: str, ctx: _Context) -> Tuple[List[ClaimResult], bool]:
        cfg = self.cfg
        pairs: List[Tuple[str, str]] = []
        abstained = False
        for s in T.sentences(answer):
            clean = T.strip_citations(s).strip()
            if _ABSTAIN.search(clean):
                abstained = True
                continue
            if clean.endswith("?") or clean.endswith(":") or _NONCLAIM.match(clean):
                continue
            if len(T.content_tokens(clean)) < 2 and not T.numbers(clean):
                continue
            pairs.append((s, clean))
        if not pairs and not abstained:
            whole = T.strip_citations(answer).strip()
            if T.content_tokens(whole) or T.numbers(whole):
                pairs = [(answer.strip(), whole)]
        if not pairs:
            return [], abstained

        cvecs = wvecs = None
        if self.embedder and ctx.windows:
            wvecs = self._emb([w.text for w in ctx.windows])
        svecs = self._emb([p[1] for p in pairs]) if self.embedder else None

        out = []
        for k, (raw, clean) in enumerate(pairs):
            out.append(self._score_claim(raw, clean, ctx, svecs[k] if svecs else None, wvecs))
        return out, abstained

    def _score_claim(self, raw: str, clean: str, ctx: _Context, svec, wvecs) -> ClaimResult:
        cfg, w = self.cfg, self._w
        toks = T.content_tokens(clean)
        bi = T.bigrams(toks)
        per_chunk: Dict[int, float] = {}
        best_s, best_win = 0.0, None
        for n, win in enumerate(ctx.windows):
            r = win.idx.recall(toks, w)
            b = len(bi & win.bigrams) / len(bi) if bi else r
            s = 0.75 * r + 0.25 * b
            if svec is not None:
                s = 0.5 * s + 0.5 * self._esim(svec, wvecs[n])
            per_chunk[win.chunk] = max(per_chunk.get(win.chunk, 0.0), s)
            if s > best_s:
                best_s, best_win = s, win
        for i, ix in enumerate(ctx.idx):
            per_chunk[i] = max(per_chunk.get(i, 0.0), 0.9 * ix.recall(toks, w))
        support = max([best_s, 0.75 * ctx.all_idx.recall(toks, w)] + list(per_chunk.values()) or [0.0])
        if not ctx.chunks:
            support = 0.0

        flags: List[str] = []
        score = support

        # numbers must appear in the context
        cnums = T.numbers(clean)
        miss_n = sorted(n for n in cnums if n not in ctx.numbers)
        if miss_n:
            score *= 0.45
            flags.append("NUMBER_NOT_IN_CONTEXT")

        # named entities must appear in the context
        miss_e = []
        for display, stems in T.entities(clean):
            if any(ctx.all_idx.hit(s) == 0.0 for s in stems):
                miss_e.append(display)
        if miss_e:
            score *= 0.7 ** min(len(miss_e), 3)
            flags.append("ENTITY_NOT_IN_CONTEXT")

        # polarity flip against the best-matching window
        if best_win is not None and best_s >= 0.5 and T.has_negation(clean) != best_win.neg:
            score *= 0.5
            flags.append("POSSIBLE_CONTRADICTION")

        # citation check
        cited = T.citations(raw)
        by_id = {c.id: i for i, c in enumerate(ctx.chunks)}
        for m in cited:
            i = by_id.get(m)
            if i is None and m.isdigit() and 1 <= int(m) <= len(ctx.chunks):
                i = int(m) - 1
            if i is None:
                if m.isdigit():
                    flags.append("CITATION_UNRESOLVED")
            elif per_chunk.get(i, 0.0) < cfg.support_min:
                flags.append("CITATION_MISMATCH")

        score = round(max(0.0, min(1.0, score)), 3)
        status = "supported" if score >= cfg.support_ok else "unsupported" if score < cfg.support_min else "weak"
        best_chunk = ctx.chunks[best_win.chunk].id if best_win else None
        return ClaimResult(raw, score, status, best_chunk, (best_win.text[:160] if best_win else ""),
                           flags, miss_n, miss_e, best_win.chunk if best_win else None)

    def _groundedness(self, claims: List[ClaimResult], abstained: bool, flags: List[Flag]) -> float:
        cfg = self.cfg
        if not claims:
            if not abstained:
                flags.append(Flag("NO_CHECKABLE_CLAIMS", "medium", "Answer contains nothing that can be checked against context."))
                return 0.5
            return 1.0
        wts = [max(1, len(T.content_tokens(c.text))) for c in claims]
        mean = sum(c.score * w for c, w in zip(claims, wts)) / sum(wts)
        g = 0.7 * mean + 0.3 * min(c.score for c in claims)

        uns = [c for c in claims if c.status == "unsupported"]
        frac = len(uns) / len(claims)
        if uns:
            sev = "high" if frac > cfg.max_unsupported_fraction or g < 0.4 else "medium"
            flags.append(Flag("UNGROUNDED_CLAIMS", sev, f"{len(uns)}/{len(claims)} claims not supported by context, e.g. \"{uns[0].text[:90]}\""))
        for code, sev, msg in (
            ("NUMBER_NOT_IN_CONTEXT", "high", "Numbers in the answer do not appear in the context"),
            ("POSSIBLE_CONTRADICTION", "high", "Answer polarity differs from matching context"),
            ("ENTITY_NOT_IN_CONTEXT", "medium", "Named entities in the answer do not appear in the context"),
            ("CITATION_MISMATCH", "high", "Cited chunk does not support the claim"),
            ("CITATION_UNRESOLVED", "medium", "Citation marker does not match any retrieved chunk"),
        ):
            hit = [c for c in claims if code in c.flags]
            if hit:
                detail = ""
                if code == "NUMBER_NOT_IN_CONTEXT":
                    detail = ": " + ", ".join(sorted({n for c in hit for n in c.missing_numbers}))
                if code == "ENTITY_NOT_IN_CONTEXT":
                    detail = ": " + ", ".join(sorted({e for c in hit for e in c.missing_entities}))
                flags.append(Flag(code, sev, f"{msg}{detail} ({len(hit)} claim{'s' if len(hit) > 1 else ''})"))
        return g

    def _answer_relevance(self, query: str, answer: str, abstained: bool, flags: List[Flag]) -> float:
        if abstained:
            return 1.0
        q = list(dict.fromkeys(T.query_tokens(query)))
        a = T.content_tokens(answer)
        if not q:
            return 0.7
        cov = _TokIndex(a).recall(q, self._w)
        if len(a) < 4:
            return max(cov, 0.6)
        if cov < 0.2:
            flags.append(Flag("OFF_TOPIC_ANSWER", "medium", "Answer shares almost no terms with the question."))
        return min(1.0, cov / 0.6)  # a good answer rarely repeats every query term

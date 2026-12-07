"""Tokenisation and light linguistic helpers. Pure standard library."""
from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with from as into over under about
    than that this these those is are was were be been being am do does did done have has had having
    it its they them their he she his her we our you your i me my not no nor so such can could should
    would will shall may might must also which who whom whose what when where why how there here very
    more most some any each other both few many much own same just only s t don doesn didn isn aren
    wasn weren won couldn shouldn wouldn hasn haven hadn yes up out off all""".split()
)

_NUM = r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?"
_TOKEN_RE = re.compile(_NUM + r"|[a-z][a-z0-9]*")
_NUM_RE = re.compile(_NUM)
_NEG_RE = re.compile(r"\b(?:not|no|never|none|neither|nor|cannot|without)\b|n't\b", re.I)
_CITE_RE = re.compile(r"\[(\w[\w.:-]*)\](?!\()")
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n+")
_ABBR = ("dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e.", "vs.", "etc.", "inc.", "ltd.", "u.s.", "no.", "fig.", "approx.")


def norm_number(s: str) -> str:
    s = s.replace(",", "")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f.is_integer() else repr(round(f, 6))


def is_number(tok: str) -> bool:
    return bool(tok) and tok[0].isdigit() and tok.replace(".", "").isdigit()


def stem(w: str) -> str:
    """Very small suffix stripper; consistent rather than linguistically perfect."""
    if is_number(w):
        return w
    if len(w) > 3:
        for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("edly", ""), ("ed", ""), ("ly", ""),
                         ("ches", "ch"), ("shes", "sh"), ("xes", "x"), ("zes", "z"), ("s", "")):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                if suf == "s" and w.endswith("ss"):
                    continue
                w = w[: len(w) - len(suf)] + rep
                break
    if len(w) >= 3 and w.endswith("e"):
        w = w[:-1]
    return w


def strip_markdown(text: str) -> str:
    text = re.sub(r"(\*\*|__|`+)", "", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", text, flags=re.M)
    return text.replace("\u2019", "'")


def strip_citations(text: str) -> str:
    return re.sub(r"\s*" + _CITE_RE.pattern, "", text)


def citations(text: str) -> List[str]:
    return _CITE_RE.findall(text)


def tokens(text: str) -> List[str]:
    out = []
    for m in _TOKEN_RE.findall(text.lower().replace("\u2019", "'")):
        out.append(norm_number(m) if m[0].isdigit() else m)
    return out


def content_tokens(text: str) -> List[str]:
    """Stemmed, stopword-free tokens in order (numbers kept, normalised)."""
    out = []
    for t in tokens(strip_citations(text)):
        if is_number(t):
            out.append(t)
        elif t not in STOPWORDS and len(t) > 1:
            out.append(stem(t))
    return out


_QUESTION_FILLER = {stem(w) for w in (
    "long often tell please explain describe give kept exactly approximately current currently "
    "determine mean means list show state").split()}


def query_tokens(query: str) -> List[str]:
    """Content tokens of a question, minus generic question filler ('how long', 'tell me')."""
    return [t for t in content_tokens(query) if t not in _QUESTION_FILLER]


def bigrams(toks: List[str]) -> Set[Tuple[str, str]]:
    return set(zip(toks, toks[1:]))


def numbers(text: str) -> Set[str]:
    text = strip_citations(text)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.M)
    return {norm_number(m) for m in _NUM_RE.findall(text)}


_ENT_RE = re.compile(r"\b[A-Z][A-Za-z0-9&-]+(?:\s+[A-Z][A-Za-z0-9&-]+)*")


def entities(sentence: str) -> List[Tuple[str, List[str]]]:
    """Capitalised spans as (display text, stems), ignoring a lone sentence-initial word."""
    sentence = strip_citations(sentence)
    out = []
    for m in _ENT_RE.finditer(sentence):
        words = m.group(0).split()
        if m.start() == 0 and len(words) == 1:
            continue
        if m.start() == 0:
            words = words[1:] if words[0].lower() in STOPWORDS else words
        words = [w for w in words if w.lower() not in STOPWORDS]
        if words:
            out.append((" ".join(words), [stem(w.lower()) for w in words]))
    return out


def has_negation(text: str) -> bool:
    return bool(_NEG_RE.search(text))


def sentences(text: str) -> List[str]:
    raw = [p.strip() for p in _SPLIT_RE.split(strip_markdown(text)) if p and p.strip()]
    out: List[str] = []
    for p in raw:
        if out and (out[-1].lower().endswith(_ABBR) or re.fullmatch(r"(?:\[\w[\w.:-]*\]\s*)+[.]?", p)):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def jaccard(a: Iterable, b: Iterable) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0

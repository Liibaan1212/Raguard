# ragtrust

Offline trust scoring for RAG pipelines. Flags **ungrounded answers** and **irrelevant retrieval** before they reach users.

- Zero dependencies, pure standard library, no network, no model downloads, no LLM calls
- Sub-millisecond per answer; deterministic, so it is safe to run in CI
- Explains itself: every flag points at the claim or chunk responsible

## Quick start

```python
from ragtrust import TrustScorer

scorer = TrustScorer()
text, report = scorer.guard(
    query="What is the refund window for annual plans?",
    answer="Annual plans can be refunded within 60 days. [policy-7]",
    chunks=[{"id": "policy-7", "text": "Annual plans can be refunded within 30 days."}],
    fallback="I couldn't find a reliable answer.",
)
print(report.summary())   # BLOCK trust=0.40 ... NUMBER_NOT_IN_CONTEXT: 60
```

`chunks` may be strings, dicts (`text` / `content` / `page_content`, optional `id`), or
LangChain / LlamaIndex-style objects.

## What it checks

**Retrieval** (`report.retrieval`)
| Flag | Meaning |
|---|---|
| `EMPTY_RETRIEVAL` | nothing retrieved |
| `NO_RELEVANT_CONTEXT` | no chunk is relevant to the query |
| `PARTIAL_COVERAGE` | some query terms appear in no chunk (listed) |
| `IRRELEVANT_CHUNKS` / `REDUNDANT_CHUNKS` | noise in the context window (info only) |

**Grounding** (`report.groundedness`), per claim (sentence), against sentence-level windows of the context
| Flag | Meaning |
|---|---|
| `UNGROUNDED_CLAIMS` | claims with weak support; `report.unsupported_claims()` lists them |
| `NUMBER_NOT_IN_CONTEXT` | a number in the answer appears nowhere in the context |
| `ENTITY_NOT_IN_CONTEXT` | a named entity in the answer appears nowhere in the context |
| `POSSIBLE_CONTRADICTION` | answer polarity (negation) differs from the best matching passage |
| `CITATION_MISMATCH` / `CITATION_UNRESOLVED` | `[1]` / `[policy-7]` points at a chunk that does not support the claim, or at nothing |
| `OFF_TOPIC_ANSWER` | answer shares almost nothing with the question |
| `ABSTAINED` | "I don't know" style answers are treated as safe, even when retrieval was bad |

`trust = 0.55·grounded + 0.30·retrieval + 0.15·answer_relevance`, capped when grounding or retrieval is very low.
Verdict: **PASS** ≥ 0.70, **REVIEW** ≥ 0.45, else **BLOCK**. Any *high* severity flag prevents a PASS.

A chunk that strongly supports an on-topic answer counts as relevant even when its wording differs from the query,
so synonym-heavy queries are not falsely blocked.

## Wiring it in

```python
text, report = scorer.guard(q, answer, chunks, fallback="...", review_notice="Please verify against the sources.")
safe = scorer.redact(answer, report)       # drop only the unsupported sentences
log(report.to_dict())                       # JSON-serialisable
```

## CLI

```bash
# input: JSONL with {query, answer, chunks[, label]}
python -m ragtrust score data.jsonl --pretty
python -m ragtrust score data.jsonl -o scored.jsonl --fail-under 0.5   # exit 1 = CI gate
python -m ragtrust eval labelled.jsonl      # AUROC + best flag threshold; label: "good"/"bad"
```

## Tuning

```python
from ragtrust import TrustScorer, Config
scorer = TrustScorer(
    Config(pass_threshold=0.8, review_threshold=0.5),
    background=open("corpus_passages.txt"),  # one passage per line: sharper term weighting (IDF)
    embedder=my_local_embedder,              # optional: list[str] -> list[vector], blended 50/50
)
```

Run `python -m ragtrust eval` on a few dozen labelled examples from *your* domain and set thresholds from that;
the defaults are sensible but not calibrated to your data.

## Honest limitations

This is a fast lexical + structural screen, not an entailment model.
- It is strongest at catching invented facts, wrong numbers, unknown entities, negation flips, bad citations and off-topic retrieval.
- Heavy paraphrase lowers lexical support, which tends to produce REVIEW rather than BLOCK. Plug in a local embedder to improve this.
- Subtle reasoning errors using only words present in the context (e.g. swapping which of two entities did what) can slip through.
- Rule-based sentence/negation handling is English-oriented.

Use it as the cheap first gate; route REVIEW to a heavier check (NLI model, LLM judge, or a human).

## Tests

```bash
python -m unittest discover -s tests -v
```

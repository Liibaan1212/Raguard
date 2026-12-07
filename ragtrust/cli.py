"""Command line: score JSONL files, evaluate thresholds, run a demo."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Iterator

from .calibrate import evaluate
from .scorer import Config, TrustScorer

_Q = ("query", "question")
_A = ("answer", "response", "output")
_C = ("chunks", "contexts", "context", "documents", "retrieved")


def _pick(d: Dict[str, Any], keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    fh = sys.stdin if path == "-" else open(path, encoding="utf-8")
    with fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                chunks = _pick(d, _C, [])
                if isinstance(chunks, str):
                    chunks = [chunks]
                yield {**d, "query": _pick(d, _Q, ""), "answer": _pick(d, _A, ""), "chunks": chunks}


def _scorer(args) -> TrustScorer:
    cfg = Config(pass_threshold=args.pass_at, review_threshold=args.review_at)
    bg = None
    if getattr(args, "background", None):
        with open(args.background, encoding="utf-8") as fh:
            bg = [l.strip() for l in fh if l.strip()]
    return TrustScorer(cfg, background=bg)


def cmd_score(args) -> int:
    sc = _scorer(args)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    worst, counts = 1.0, {"PASS": 0, "REVIEW": 0, "BLOCK": 0}
    for i, ex in enumerate(read_jsonl(args.input)):
        r = sc.score(ex["query"], ex["answer"], ex["chunks"])
        counts[r.verdict] += 1
        worst = min(worst, r.trust)
        if args.pretty:
            print(f"#{i} Q: {ex['query'][:80]}\n{r.summary()}\n", file=out)
        else:
            print(json.dumps({"index": i, **r.to_dict()}), file=out)
    print(f"PASS={counts['PASS']} REVIEW={counts['REVIEW']} BLOCK={counts['BLOCK']} min_trust={worst:.2f}", file=sys.stderr)
    return 1 if args.fail_under is not None and worst < args.fail_under else 0


def cmd_eval(args) -> int:
    print(json.dumps(evaluate(read_jsonl(args.input), _scorer(args)), indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ragtrust", description="Offline trust scoring for RAG pipelines")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("input", help="JSONL path or - for stdin: {query, answer, chunks[, label]}")
        sp.add_argument("--background", help="text file, one corpus document/passage per line (sharpens term weights)")
        sp.add_argument("--pass-at", type=float, default=0.70)
        sp.add_argument("--review-at", type=float, default=0.45)

    s = sub.add_parser("score", help="score every line of a JSONL file")
    common(s)
    s.add_argument("-o", "--output")
    s.add_argument("--pretty", action="store_true", help="human-readable report instead of JSONL")
    s.add_argument("--fail-under", type=float, help="exit 1 if any trust score is below this (CI gate)")
    s.set_defaults(fn=cmd_score)

    e = sub.add_parser("eval", help="AUROC + best flag threshold on labelled JSONL")
    common(e)
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

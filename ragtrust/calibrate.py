"""Evaluate / calibrate thresholds against your own labelled examples (offline)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

from .scorer import TrustScorer


def auroc(scores: List[float], bad: List[bool]) -> float:
    """P(random bad example scores lower trust than random good one)."""
    pos = [s for s, b in zip(scores, bad) if b]
    neg = [s for s, b in zip(scores, bad) if not b]
    if not pos or not neg:
        return float("nan")
    wins = sum((p < n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def is_bad(ex: Dict[str, Any]) -> bool:
    lab = ex.get("label", ex.get("ok"))
    if isinstance(lab, bool):
        return not lab if "ok" in ex and "label" not in ex else lab is False
    return str(lab).lower() in {"bad", "fail", "hallucinated", "ungrounded", "irrelevant", "0", "false"}


def evaluate(examples: Iterable[Dict[str, Any]], scorer: TrustScorer | None = None) -> Dict[str, Any]:
    """examples: dicts with query, answer, chunks and label ('good'/'bad' or ok=True/False)."""
    scorer = scorer or TrustScorer()
    rows = []
    for ex in examples:
        r = scorer.score(ex["query"], ex["answer"], ex.get("chunks"))
        rows.append((r.trust, is_bad(ex)))
    scores, bad = [r[0] for r in rows], [r[1] for r in rows]
    best = {"threshold": None, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in sorted(set(scores)) + [1.01]:
        flagged = [s < t for s in scores]
        tp = sum(f and b for f, b in zip(flagged, bad))
        fp = sum(f and not b for f, b in zip(flagged, bad))
        fn = sum((not f) and b for f, b in zip(flagged, bad))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best["f1"]:
            best = {"threshold": round(t, 3), "f1": round(f1, 3), "precision": round(p, 3), "recall": round(r, 3)}
    return {"n": len(rows), "n_bad": sum(bad), "auroc": round(auroc(scores, bad), 3),
            "best_flag_threshold": best}

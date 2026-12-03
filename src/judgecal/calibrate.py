"""Compare an LLM-as-a-judge with human pairwise preferences.

Each record is one pairwise comparison of responses A and B:

    {"id": "q1", "human": "A", "judge": "A", "judge_swapped": "B", "len_a": 410, "len_b": 220}

* human / judge: "A", "B" or "tie".
* judge_swapped (optional): the judge's verdict when the two responses were shown in the opposite
  order, mapped back to the original labels. A consistent judge gives the same verdict as `judge`.
* len_a / len_b (optional): response lengths, used for the length-bias check.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Sequence

LABELS = ("A", "B", "tie")


def load_records(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("expected a JSON list of records")
    for i, r in enumerate(data):
        if not isinstance(r, dict):
            raise ValueError(f"record {i}: each record must be a JSON object")
        for key in ("human", "judge"):
            if r.get(key) not in LABELS:
                raise ValueError(f"record {i}: {key!r} must be one of {LABELS}, got {r.get(key)!r}")
        if "judge_swapped" in r and r["judge_swapped"] not in LABELS:
            raise ValueError(f"record {i}: bad judge_swapped {r['judge_swapped']!r}")
        for key in ("len_a", "len_b"):
            if key in r and (isinstance(r[key], bool) or not isinstance(r[key], (int, float)) or r[key] < 0):
                raise ValueError(f"record {i}: {key!r} must be a non-negative number")
    return data


def agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa: agreement beyond chance. 1 = perfect, 0 = chance, <0 = worse than chance."""
    po = agreement(a, b)
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in set(ca) | set(cb))
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def kappa_ci(a: Sequence[str], b: Sequence[str], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = random.Random(seed)
    n = len(a)
    ks = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort()
    return ks[int(0.025 * n_boot)], ks[min(n_boot - 1, int(0.975 * n_boot))]


def confusion(human: Sequence[str], judge: Sequence[str]) -> dict[str, dict[str, int]]:
    if len(human) != len(judge):
        raise ValueError("human and judge labels must have equal lengths")
    invalid = [label for label in list(human) + list(judge) if label not in LABELS]
    if invalid:
        raise ValueError(f"labels must be one of {LABELS}")
    m = {h: {j: 0 for j in LABELS} for h in LABELS}
    for h, j in zip(human, judge):
        m[h][j] += 1
    return m


def position_bias(records: Sequence[dict]) -> dict[str, float]:
    """How much the judge's verdict depends on which response came first."""
    both = [r for r in records if "judge_swapped" in r]
    if not both:
        return {}
    flips = sum(r["judge"] != r["judge_swapped"] for r in both)
    # A first-position preference shows up as the judge choosing the response shown first both times.
    # In original labels: normal order shows A first, swapped order shows B first.
    first_both = sum(r["judge"] == "A" and r["judge_swapped"] == "B" for r in both)
    second_both = sum(r["judge"] == "B" and r["judge_swapped"] == "A" for r in both)
    n = len(both)
    return {"n": n, "flip_rate": flips / n, "prefers_first_position": first_both / n,
            "prefers_second_position": second_both / n}


def length_bias(records: Sequence[dict]) -> dict[str, float]:
    """Does the judge pick the longer response more often than humans do?"""
    rows = [r for r in records if "len_a" in r and "len_b" in r and r["len_a"] != r["len_b"]]
    decided = [r for r in rows if r["judge"] != "tie" and r["human"] != "tie"]
    if not decided:
        return {}

    def picks_longer(r, who):
        longer = "A" if r["len_a"] > r["len_b"] else "B"
        return r[who] == longer

    j = sum(picks_longer(r, "judge") for r in decided) / len(decided)
    h = sum(picks_longer(r, "human") for r in decided) / len(decided)
    return {"n": len(decided), "judge_picks_longer": j, "human_picks_longer": h, "gap": j - h}


def calibration_report(records: Sequence[dict]) -> dict:
    human = [r["human"] for r in records]
    judge = [r["judge"] for r in records]
    lo, hi = kappa_ci(human, judge)
    return {
        "n": len(records),
        "agreement": round(agreement(human, judge), 4),
        "kappa": round(cohen_kappa(human, judge), 4),
        "kappa_ci95": [round(lo, 4), round(hi, 4)],
        "confusion_human_by_judge": confusion(human, judge),
        "position_bias": {k: round(v, 4) for k, v in position_bias(records).items()},
        "length_bias": {k: round(v, 4) for k, v in length_bias(records).items()},
    }

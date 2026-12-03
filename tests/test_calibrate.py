import json
from pathlib import Path

import pytest

from judgecal import (agreement, calibration_report, cohen_kappa, confusion, kappa_ci, length_bias,
                      load_records, position_bias)
from judgecal.cli import main

EX = Path(__file__).resolve().parent.parent / "examples"


def test_kappa_perfect_chance_and_worse_than_chance():
    assert cohen_kappa(list("AABB"), list("AABB")) == 1.0
    assert cohen_kappa(list("AABB"), list("ABAB")) == pytest.approx(0.0)
    assert cohen_kappa(list("AABB"), list("BBAA")) == pytest.approx(-1.0)


def test_kappa_single_label_edge_case():
    assert cohen_kappa(["A", "A"], ["A", "A"]) == 1.0


def test_agreement_requires_matching_lengths():
    assert agreement(["A", "B"], ["A", "A"]) == 0.5
    with pytest.raises(ValueError):
        agreement(["A"], ["A", "B"])


def test_confusion_counts():
    m = confusion(["A", "A", "B"], ["A", "B", "B"])
    assert m["A"] == {"A": 1, "B": 1, "tie": 0} and m["B"]["B"] == 1


def test_kappa_ci_contains_point_estimate_for_noisy_judge():
    h = list("AB" * 30)
    j = [x if i % 4 else ("B" if x == "A" else "A") for i, x in enumerate(h)]
    lo, hi = kappa_ci(h, j)
    assert lo <= cohen_kappa(h, j) <= hi


def test_position_bias_detects_first_position_preference():
    # normal order shows A first, swapped shows B first; always picking the first-shown response
    recs = [{"human": "A", "judge": "A", "judge_swapped": "B"} for _ in range(4)]
    r = position_bias(recs)
    assert r["prefers_first_position"] == 1.0 and r["flip_rate"] == 1.0
    stable = [{"human": "A", "judge": "A", "judge_swapped": "A"}] * 3
    assert position_bias(stable)["flip_rate"] == 0.0
    assert position_bias([{"human": "A", "judge": "A"}]) == {}


def test_length_bias_gap():
    recs = [
        {"human": "A", "judge": "B", "len_a": 100, "len_b": 300},   # judge picks longer, human shorter
        {"human": "A", "judge": "B", "len_a": 100, "len_b": 300},
        {"human": "B", "judge": "B", "len_a": 100, "len_b": 300},   # both longer
        {"human": "A", "judge": "tie", "len_a": 100, "len_b": 300},  # ignored: tie
        {"human": "A", "judge": "A", "len_a": 200, "len_b": 200},    # ignored: equal length
    ]
    r = length_bias(recs)
    assert r["n"] == 3 and r["judge_picks_longer"] == 1.0
    assert r["human_picks_longer"] == pytest.approx(1 / 3) and r["gap"] == pytest.approx(2 / 3)


def test_load_records_validates(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([{"human": "A", "judge": "C"}]))
    with pytest.raises(ValueError, match="record 0"):
        load_records(p)
    p.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ValueError):
        load_records(p)


def test_report_and_cli_on_synthetic_file(capsys):
    rep = calibration_report(load_records(EX / "synthetic_judgments.json"))
    assert rep["n"] == 60 and -1 <= rep["kappa"] <= 1
    assert main([str(EX / "synthetic_judgments.json")]) == 0
    capsys.readouterr()
    assert main([str(EX / "synthetic_judgments.json"), "--min-kappa", "0.95"]) == 1



def test_confusion_rejects_mismatched_lengths_and_unknown_labels():
    with pytest.raises(ValueError, match="equal lengths"):
        confusion(["A"], ["A", "B"])
    with pytest.raises(ValueError, match="labels"):
        confusion(["A"], ["unknown"])


def test_kappa_ci_rejects_empty_mismatched_and_zero_bootstrap():
    with pytest.raises(ValueError):
        kappa_ci([], [])
    with pytest.raises(ValueError):
        kappa_ci(["A"], ["A", "B"])
    with pytest.raises(ValueError):
        kappa_ci(["A"], ["A"], n_boot=0)


def test_load_records_rejects_non_object_rows_and_bad_lengths(tmp_path):
    p = tmp_path / "records.json"
    p.write_text(json.dumps([["A", "B"]]))
    with pytest.raises(ValueError, match="record 0"):
        load_records(p)
    p.write_text(json.dumps([{"human": "A", "judge": "A", "len_a": -1}]))
    with pytest.raises(ValueError, match="len_a"):
        load_records(p)

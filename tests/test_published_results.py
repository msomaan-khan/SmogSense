"""Check published aggregates without loading measurements or model weights."""

import csv
import json
from math import isclose
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def record(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_warning_metrics_match_counts():
    for path in (
        "14/v2_warning_rules.csv",
        "15/daily_comparison.csv",
        "16/daily_transformer.csv",
        "17/daily_test.csv",
        "17/v2_transfer.csv",
    ):
        table = rows(path)
        assert table, path
        for row in table:
            tp, fp, fn = (int(row[key]) for key in ("TP", "FP", "FN"))
            assert min(tp, fp, fn) >= 0
            if "Days" in row:
                assert tp + fp + fn <= int(row["Days"])
            if "Smog_days" in row:
                assert tp + fn == int(row["Smog_days"])
            for key, expected in (
                ("Precision", tp / (tp + fp)),
                ("Recall", tp / (tp + fn)),
                ("F1", 2 * tp / (2 * tp + fp + fn)),
            ):
                assert isclose(float(row[key]), expected, abs_tol=1e-7), (path, row, key)


def test_months_reconcile_with_final_scores():
    months = rows("17/daily_by_month.csv")
    totals = rows("17/daily_test.csv")
    assert {m["Model"] for m in months} == {r["Model"] for r in totals}
    for row in totals:
        parts = [m for m in months if m["Model"] == row["Model"]]
        assert len(parts) == len({m["Month"] for m in parts})
        for key in ("Days", "Smog_days", "TP", "FP", "FN"):
            assert sum(int(m[key]) for m in parts) == int(row[key]), (row["Model"], key)


def test_frozen_final_comparison():
    daily = record("14/daily_protocol.json")
    plan = record("16/frozen_system.json")
    protocol = record("17/final_protocol.json")
    opened = record("17/test_opened.json")
    primary = record("17/primary_result.json")
    assert daily["v1_sha256"]["test"] == plan["v1_sha256"]["test"] == opened["sha256"]
    assert protocol["v1_test_sha256"] == opened["sha256"]
    assert protocol["training_performed"] is False
    assert protocol["cutoffs_changed"] is False
    assert protocol["primary"] == plan["primary_comparison"]
    assert primary["main"] == plan["main_entry"] == "LSTM"
    assert primary["reference"] == "Mean rule"
    scores = {r["Model"]: float(r["F1"]) for r in rows("17/daily_test.csv")}
    for role in ("main", "reference"):
        assert isclose(primary["F1_" + role], scores[primary[role]])
    gap = scores[primary["main"]] - scores[primary["reference"]]
    assert isclose(primary["difference"], gap)
    assert primary["low"] <= gap <= primary["high"]


def test_transfer_counts_across_twelve_stations():
    stations = rows("17/v2_transfer_stations.csv")
    pooled = [row for row in rows("17/v2_transfer.csv") if row["Group"] == "All stations"]
    assert {row["Model"] for row in pooled} == {row["Model"] for row in stations}
    for row in pooled:
        parts = [s for s in stations if s["Model"] == row["Model"]]
        assert len(parts) == len({s["Station"] for s in parts}) == 12
        for key in ("Days", "Smog_days", "TP", "FP", "FN"):
            assert sum(int(s[key]) for s in parts) == int(row[key]), (row["Model"], key)

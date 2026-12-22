"""Check published validation summaries without weights or private inputs."""

import csv
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def config(name):
    return json.loads((ROOT / "checkpoints" / name).read_text(encoding="utf-8"))


def check_grid(rows, keys, axes):
    expected = set(product(*axes))
    actual = {tuple(row[k] for k in keys) for row in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError(f"Missing, unexpected or duplicate combinations for {keys}")


def check_means(rows, summary, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for row in summary:
        group = tuple(row[k] for k in keys)
        members = groups.pop(group)
        for metric in metrics:
            values = [float(m[metric]) for m in members if m[metric]]
            if not values and not row[metric]:
                continue
            if not values or not isclose(mean(values), float(row[metric]), abs_tol=1e-8):
                raise ValueError(f"Mismatch for {group} in {metric}")
    if groups:
        raise ValueError(f"Missing summaries for {list(groups)}")


def check_v2():
    stations = table("08/station_quality_summary.csv")
    if (len({r["Sensor_ID"] for r in stations}),
        sum(int(r["Valid_Hours"]) for r in stations),
        sum(int(r["Expected_Hours"]) for r in stations)) != (12, 93415, 106224):
        raise ValueError("Unexpected V2 coverage")
    cfg = config("patchtst_v2.json")
    trials = table("09/tuning.csv")
    best = min(trials, key=lambda r: float(r["MAE"]))
    if len(trials) != 11 or best["Recipe"] != cfg["recipe"] or int(best["Best_Epoch"]) != cfg["standard"]["epochs"]:
        raise ValueError("Inconsistent PatchTST selection")
    features = list(cfg["features"])
    seeds = list(map(str, cfg["standard"]["seeds"]))
    runs = table("09/standard_runs.csv")
    summary = table("09/stability.csv")
    check_grid(runs, ["Experiment", "Seed"], [features, seeds])
    check_grid(summary, ["Experiment"], [features])
    for row in summary:
        for metric in ("MAE", "RMSE"):
            values = [float(r[metric]) for r in runs if r["Experiment"] == row["Experiment"]]
            # The notebook prints individual runs and means to four decimals.
            if not isclose(mean(values), float(row[metric]), abs_tol=0.000101):
                raise ValueError(f"Mismatch in {row['Experiment']} {metric}")
    folds = [f"Fold_{i+1}" for i in range(cfg["winter"]["folds"])]
    check_grid(table("09/winter_folds.csv"), ["Experiment", "Fold"], [features, folds])
    check_grid(table("09/winter_pooled.csv"), ["Experiment"], [features])
    print("V2 coverage, selection, standard averages and winter grids verified.")


def check_duration():
    from statistics import stdev
    axes = [list(config("patchtst_v2.json")["features"]), ["42", "123", "2026"]]
    keys = ["Experiment", "Seed"]
    arms = ["One", "Five", "Selected"]
    runs = table("09B/matched_runs.csv")
    scores = table("09B/summary.csv")
    check_grid(runs, keys + ["Arm"], axes + [arms])
    check_grid(table("09B/tuning.csv"), keys, axes)
    check_grid(table("09B/horizons.csv"), keys + ["Arm", "Horizon"], axes + [arms, ["6", "12", "24"]])
    check_grid(scores, ["Experiment", "Arm"], [axes[0], arms])
    schedules = config("patchtst_09B_schedules.json")
    old = {(r["Experiment"], r["Seed"]): float(r["MAE"]) for r in table("09/standard_runs.csv")}
    if len({r["Checkpoint"] for r in runs}) != 20:
        raise ValueError("Unexpected number of refits")
    for r in runs:
        key = r["Experiment"], r["Seed"]
        epochs = {"One": 1, "Five": 5, "Selected": len(schedules["_".join(key)])}
        if int(r["Epochs"]) != epochs[r["Arm"]] or int(r["Samples"]) != 36838:
            raise ValueError("Duration or sample count mismatch")
        if r["Arm"] == "One" and abs(float(r["MAE"]) - old[key]) > 0.000051:
            raise ValueError("One-epoch reproduction mismatch")
    for s in scores:
        group = [r for r in runs if all(r[k] == s[k] for k in ("Experiment", "Arm"))]
        for metric in ("MAE", "RMSE", "Bias"):
            values = [float(r[metric]) for r in group]
            for suffix, fn in [("_mean", mean), ("_std", stdev)]:
                if not isclose(fn(values), float(s[metric + suffix]), abs_tol=1e-8):
                    raise ValueError("Duration summary mismatch")
    print("09B schedules, reproduction and aggregate metrics verified.")


def check_jepa():
    cfg = config("jepa.json")
    seeds = list(map(str, cfg["seeds"]))
    arms = ["Scratch", "JEPA"]
    runs = table("10/runs.csv")
    check_grid(runs, ["Arm", "Seed"], [arms, seeds])
    check_grid(table("10/by_Horizon.csv"), ["Arm", "Seed", "Horizon"], [arms, seeds, ["6", "12", "24"]])
    epochs = [str(i + 1) for i in range(cfg["pretrain_epochs"])]
    check_grid(table("10/pretraining.csv"), ["Seed", "Epoch"], [seeds, epochs])
    pairs = table("10/paired.csv")
    check_grid(pairs, ["Seed"], [seeds])
    old = {r["Seed"]: r for r in table("09B/matched_runs.csv")
           if r["Experiment"] == "P2_Spatial" and r["Arm"] == "Five"}
    for r in runs:
        if int(r["Samples"]) != 36838 or int(r["Total_Epochs"]) != cfg["supervised_epochs"]:
            raise ValueError("Unexpected JEPA comparison budget")
        if r["Arm"] == "Scratch":
            for metric in ("MAE", "RMSE"):
                if not isclose(float(r[metric]), float(old[r["Seed"]][metric]), abs_tol=1e-6):
                    raise ValueError("Scratch control differs from 09B")
    for pair in pairs:
        values = {r["Arm"]: float(r["MAE"]) for r in runs if r["Seed"] == pair["Seed"]}
        gain = values["Scratch"] - values["JEPA"]
        for key, value in dict(values, Gain_ug_m3=gain, Gain_pct=100 * gain / values["Scratch"]).items():
            if not isclose(float(pair[key]), value, abs_tol=1e-8):
                raise ValueError("Inconsistent JEPA paired gain")
    print("JEPA schedules, matched controls and paired gains verified.")


def check_multitask():
    spec = config("multitask.json")
    rows = table("11/all_metrics.csv")
    for winter, name in [(False, "standard_summary"), (True, "winter_macro")]:
        folds = spec["folds"] if winter else ["Standard"]
        seeds = [spec["winter_seed"]] if winter else spec["seeds"]
        group = [r for r in rows if r["Fold"] in folds]
        check_grid(group, ["Fold", "Arm", "Seed", "Horizon"],
                   [folds, spec["arms"], list(map(str, seeds)), ["0", "6", "12", "24"]])
        summary = table(f"11/{name}.csv")
        check_means([r for r in group if r["Horizon"] == "0"], summary,
                    ["Arm"], [k for k in summary[0] if k != "Arm"])
    if len(rows) != 112:
        raise ValueError("Unexpected multi-task result count")
    print("Notebook 11 verified across 12 standard and 16 winter runs.")


def check_final():
    selected = config("selection.json")
    rank = table("12/ranking.csv")
    scores = table("12/seed_scores.csv")
    check_grid(scores, ["Model", "Seed"],
               [[r["Model"] for r in rank], list(map(str, selected["point_seeds"]))])
    by_model = {}
    for row in scores:
        by_model.setdefault(row["Model"], []).append(float(row["MAE"]))
    for row in rank:
        if not isclose(mean(by_model[row["Model"]]), float(row["Mean_MAE"]), abs_tol=1e-7):
            raise ValueError("Mean seed MAE mismatch")
    if min(by_model, key=lambda model: mean(by_model[model])) != selected["point"]:
        raise ValueError("Point model selection mismatch")
    rows = table("13/test_metrics.csv")
    splits = ["Temporal", "Spatial", "Spatial_future"]
    check_grid(rows, ["Split", "Gap", "Horizon"],
               [splits, ["0", "6", "12", "24"], ["0", "6", "12", "24"]])
    for r in rows:
        tp, fp, fn, tn = (int(r[k]) for k in ("TP", "FP", "FN", "TN"))
        if tp + fp + fn + tn != int(r["N"]) or tp + fn != int(r["Extreme_records"]):
            raise ValueError("Warning count mismatch")
        if not isclose(2 * tp / (2 * tp + fp + fn), float(r["F1"])):
            raise ValueError("F1 mismatch")
        if r["Horizon"] == "0":
            parts = [p for p in rows if p["Split"] == r["Split"] and
                     p["Gap"] == r["Gap"] and p["Horizon"] != "0"]
            if sum(int(p["N"]) for p in parts) != int(r["N"]):
                raise ValueError("Pooled count mismatch")
            mae = sum(float(p["MAE"]) * int(p["N"]) for p in parts) / int(r["N"])
            if not isclose(mae, float(r["MAE"]), abs_tol=1e-6):
                raise ValueError("Pooled error mismatch")
    print("Frozen selection and 48 independent evaluation rows verified.")


def main():
    check_final()
    check_multitask()
    check_jepa()
    check_duration()
    check_v2()
    policy = config("smogsense_hybrid_config.json")
    weights = config("ensemble_config.json")["E12E_Triple"]
    if weights != policy["ensemble_weights"] or not isclose(sum(weights.values()), 1):
        raise ValueError("E12E weights disagree")
    warning = config("warning_config.json")
    best = max(table("07/warning_score_summary.csv"), key=lambda r: float(r["F1"]))
    if not (float(best["Alpha"]) == warning["selected_alpha"] == policy["warning_alpha"]):
        raise ValueError("Warning selection disagrees with the validation sweep")
    seeds = list(map(str, policy["seeds"]))
    horizons = list(map(str, policy["horizons"]))
    metrics = ["MAE", "RMSE", "Precision", "Recall", "F1"]
    natural = table("07/natural_hybrid_evaluation.csv")
    check_grid(natural, ["Seed", "Horizon", "Condition", "Strategy"], [
        seeds, horizons, ["All Eligible", "No Outage", "Short Outage", "Moderate Outage"],
        ["E12E_Static", "Quantile_Static", "SmogSense_Hybrid"]])
    check_means(natural, table("07/natural_hybrid_summary.csv"), ["Condition", "Strategy"], metrics)
    for row in natural:
        if row["Condition"] == "All Eligible":
            expected = {"6": 6441, "12": 6411, "24": 6365}
            if int(row["Samples"]) != expected[row["Horizon"]]:
                raise ValueError("Unexpected natural evaluation sample count")
    for path, summary, count in [
        ("06/complete_robustness_comparison.csv", "06/complete_robustness_leaderboard.csv", 10),
        ("07/final_cross_model_results.csv", "07/final_model_leaderboard.csv", 12),
    ]:
        rows, scores = table(path), table(summary)
        if len(scores) != count:
            raise ValueError(f"Unexpected model count in {summary}")
        check_grid(rows, ["Experiment", "Seed", "Horizon", "Outage"],
                   [[r["Experiment"] for r in scores], seeds, horizons, ["0", "6", "12", "24"]])
        check_means(rows, scores, ["Experiment"], metrics + ["Extreme MAE"])
    print("Validation summaries verified across 360 + 432 simulated and 108 natural evaluations.")


if __name__ == "__main__":
    main()

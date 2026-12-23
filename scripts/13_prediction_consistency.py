r"""13_prediction_consistency.py

Mechanism analysis for the measurement side difference between targets (decision D044). Why does
averaging a person's recordings help sex prediction much more than age prediction?

For selected training sizes (config consistency), the training sets of script 06 with all five tier
tasks are refitted for both targets (age, and sex coded 0/1), with the same kernel ridge and person
grouped regularization selection, and the predictions for every recording of every test person with
all tasks are kept. For each fit, the prediction error e = prediction minus target (sex: 0/1 label)
is split into
  person part : the mean error over the person's recordings (what averaging cannot remove)
  task part   : each recording's deviation from that mean (what averaging removes)
Reported per fit: variance of each part, the within person share of error variance, ICC(1) of the
predictions across tasks, and the mean squared error with one recording versus the average of five.

Inputs : outputs/05_features_tasks_logpsd/ and its feature file; outputs/06_task_diversity_ridge/subsets.tsv
Outputs: outputs/13_prediction_consistency/
  predictions.tsv   per (target, N, resample, test person, task): prediction and target
  decomposition.tsv per (target, N, resample): variance parts, within share, ICC, MSE one versus averaged
  summary.tsv       per (target, N): means and SDs over resamples
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\13_prediction_consistency.py
Runtime: about 20 to 40 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402
from physioml.ridge import fit_predict  # noqa: E402


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def icc1(P):
    """ICC(1) of a people x tasks matrix."""
    n, k = P.shape
    grand = P.mean()
    msb = k * ((P.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msw = ((P - P.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    td, p1, st, cc = cfg["task_diversity"], cfg["paper1"], cfg["sex_target"], cfg["consistency"]
    seed = int(cfg["seed"])
    tasks = td["tiers"][td["tier"]]
    out = output_dir(__file__, args.out_root)
    in05 = REPO_ROOT / args.in_root / "05_features_tasks_logpsd"
    in06 = REPO_ROOT / args.in_root / "06_task_diversity_ridge"

    m05 = json.loads((in05 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m05["feature_file"]
    if sha256_file(feat_file) != m05["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 05; rerun 05.")
    Xraw = np.load(feat_file)["X"].astype(np.float64)
    rec = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    pool_tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    subsets = pd.read_csv(in06 / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    targets = {"age": pool_tab["age"].astype(float),
               "sex": (pool_tab["sex"].astype(str) == st["positive_class"]).astype(float)}

    X = np.hstack([Xraw, np.stack([(rec["task"] == t).to_numpy(float) for t in tasks], axis=1)])
    row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
    test_b = sorted(pool_tab.index[(pool_tab["in_test_set"].astype(str) == "True")
                                   & (pool_tab["all_tier_tasks"].astype(str) == "True")])
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    if cc["alignment"] != "indicator":
        raise ValueError("Script 13 implements the indicator alignment only.")

    sel = subsets[(subsets["k"] == cc["k"]) & subsets["n"].isin(cc["n_grid"])
                  & (subsets["resample"] < int(cc["n_resamples"]))]
    pred_rows, dec_rows = [], []
    for s in sel.itertuples():
        people, use = s.participant_ids.split(";"), s.tasks.split(";")
        keys = [(i, t) for i in people for t in use]
        idx = [row_of[k] for k in keys]
        grp = np.array([i for i, _ in keys])
        te_idx = [row_of[(i, t)] for i in test_b for t in use]
        for name, y in targets.items():
            ytr = y.loc[grp].to_numpy()
            pred, alpha, _ = fit_predict(X[idx], ytr, grp, X[te_idx], alphas, int(td["inner_folds"]),
                                         rng_for(seed, 6, s.n, s.resample, s.k, 1))
            P = pred.reshape(len(test_b), len(use))
            yt = y.loc[test_b].to_numpy()
            E = P - yt[:, None]
            person = E.mean(axis=1)
            within = E - person[:, None]
            v_person, v_within = float(person.var(ddof=1)), float(within.var(ddof=1))
            mse_one = float((E[:, use.index("RestingState")] ** 2).mean())
            mse_avg = float((person ** 2).mean())
            dec_rows.append({"target": name, "n": s.n, "resample": s.resample, "alpha": alpha,
                             "var_error_person": v_person, "var_error_within": v_within,
                             "within_share": v_within / (v_person + v_within),
                             "icc_predictions": icc1(P), "mse_rest_only": mse_one, "mse_averaged": mse_avg,
                             "mse_reduction_share": 1 - mse_avg / mse_one,
                             "var_target": float(yt.var(ddof=1))})
            for i, pid in enumerate(test_b):
                for j, t in enumerate(use):
                    pred_rows.append({"target": name, "n": s.n, "resample": s.resample, "participant_id": pid,
                                      "task": t, "prediction": float(P[i, j]), "true": float(yt[i])})
        print(f"  N = {s.n}, resample {s.resample} done")

    pd.DataFrame(pred_rows).to_csv(out / "predictions.tsv", sep="\t", index=False, lineterminator="\n")
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(out / "decomposition.tsv", sep="\t", index=False, lineterminator="\n")
    g = dec.groupby(["target", "n"])
    cols = ["within_share", "icc_predictions", "mse_reduction_share", "var_error_person", "var_error_within"]
    summ = pd.concat({f"{c}_mean": g[c].mean() for c in cols} | {f"{c}_sd": g[c].std(ddof=1) for c in cols}, axis=1)
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")

    m06 = json.loads((in06 / "run_manifest.json").read_text(encoding="utf-8"))
    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m05["feature_file_sha256"],
                           "subsets06_sha256": sha256_file(in06 / "subsets.tsv"),
                           "task_pool_sha256": sha256_file(in05 / "task_pool.tsv"),
                           "script06_git_commit": m06.get("git_commit")},
                   extra={"n_test_people": len(test_b), "settings": cc})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

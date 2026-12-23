r"""14_per_task_accuracy.py

Follow up of the mechanism analysis (decision D045). From the per recording predictions of script 13,
for each target and training size: accuracy of each single recording (MSE, MAE; AUC for sex), the
correlation of each recording's error with the resting state error, and the accuracy of resting
state alone, of the four movies averaged, and of all five averaged. No model fitting.

Inputs : outputs/13_prediction_consistency/predictions.tsv
Outputs: outputs/14_per_task_accuracy/
  per_task.tsv          per (target, N, task): mean over resamples of MSE, MAE, AUC (sex)
  error_correlation.tsv per (target, N, task): mean correlation of errors with resting state errors
  combinations.tsv      per (target, N, combination): MAE (age) or AUC (sex), mean and SD over resamples
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\14_per_task_accuracy.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc  # noqa: E402
from physioml.provenance import REPO_ROOT, output_dir, sha256_file, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    out = output_dir(__file__, args.out_root)
    f13 = REPO_ROOT / args.in_root / "13_prediction_consistency" / "predictions.tsv"
    p = pd.read_csv(f13, sep="\t", dtype={"participant_id": str})
    p["err"] = p["prediction"] - p["true"]

    per, cors, combos = [], [], []
    for (tg, n), d in p.groupby(["target", "n"]):
        for (r, task), g in d.groupby(["resample", "task"]):
            per.append({"target": tg, "n": n, "resample": r, "task": task, "mse": float((g["err"] ** 2).mean()),
                        "mae": float(g["err"].abs().mean()),
                        "auc": auc(g["true"].to_numpy(), g["prediction"].to_numpy()) if tg == "sex" else np.nan})
        piv = d.pivot_table(index=["resample", "participant_id"], columns="task", values="prediction")
        tru = d.groupby(["resample", "participant_id"])["true"].first()
        E = piv.sub(tru, axis=0)
        for r, Er in E.groupby(level=0):
            c = Er.corr()["RestingState"]
            for task, v in c.items():
                cors.append({"target": tg, "n": n, "resample": r, "task": task, "corr_with_rest_error": float(v)})
        movies = [c for c in piv.columns if c != "RestingState"]
        variants = {"rest_only": piv["RestingState"], "movies_averaged": piv[movies].mean(axis=1),
                    "all_averaged": piv.mean(axis=1)}
        for name, v in variants.items():
            for r, vr in v.groupby(level=0):
                tr = tru.loc[vr.index]
                score = float((vr - tr).abs().mean()) if tg == "age" else auc(tr.to_numpy(), vr.to_numpy())
                combos.append({"target": tg, "n": n, "resample": r, "combination": name,
                               "metric": "mae" if tg == "age" else "auc", "value": score})

    per = pd.DataFrame(per).groupby(["target", "n", "task"])[["mse", "mae", "auc"]].mean()
    per.to_csv(out / "per_task.tsv", sep="\t", lineterminator="\n")
    pd.DataFrame(cors).groupby(["target", "n", "task"])["corr_with_rest_error"].mean() \
        .to_csv(out / "error_correlation.tsv", sep="\t", lineterminator="\n")
    cb = pd.DataFrame(combos).groupby(["target", "n", "combination", "metric"])["value"].agg(["mean", "std"])
    cb.to_csv(out / "combinations.tsv", sep="\t", lineterminator="\n")
    write_manifest(out, __file__, args.out_root, inputs={"predictions13_sha256": sha256_file(f13)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

r"""20_learning_curves_spectra19.py

Channel control for the model comparison (decision D052). The spectral ridge model of scripts 04
(age) and 10 (sex) uses all 129 channels, while the covariance model (script 16) and the deep
network (script 19) use the 19 channel subset of config covariance. This script refits the spectral
ridge model on the columns of the script 03 feature file that belong to those 19 channels only
(both conditions, all frequencies), on exactly the training subsets and fixed test set of script 04,
with the same pipeline (standardization and RidgeCV with efficient leave one out).

Inputs : outputs/03_features_rest_logpsd/ (manifest, participants, feature_index) and its feature file;
         outputs/04_learning_curves_ridge/ (subsets, test set)
Outputs: outputs/20_learning_curves_spectra19/
  results.tsv   per (target, N, resample): MAE and R2 (age) or AUC and balanced accuracy (sex),
                chosen strength, collapse flag
  summary.tsv   per (target, N): mean, SD, 2.5 and 97.5 percentiles, collapse share
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\20_learning_curves_spectra19.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc, balanced_accuracy  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    p1, td, st, cv = cfg["paper1"], cfg["task_diversity"], cfg["sex_target"], cfg["covariance"]
    out = output_dir(__file__, args.out_root)
    in03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd"
    in04 = REPO_ROOT / args.in_root / "04_learning_curves_ridge"
    m03 = json.loads((in03 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m03["feature_file"]
    if sha256_file(feat_file) != m03["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 03; rerun 03.")

    fidx = pd.read_csv(in03 / "feature_index.tsv", sep="\t")
    missing = sorted(set(cv["channels"]) - set(fidx["channel"]))
    if missing:
        raise ValueError(f"Channels not in the script 03 features: {missing}")
    cols = fidx.loc[fidx["channel"].isin(cv["channels"]), "column"].to_numpy()
    z = np.load(feat_file)
    X, ids = z["X"][:, cols].astype(np.float64), z["participant_id"]
    pos = {pid: i for i, pid in enumerate(ids)}
    meta = pd.read_csv(in03 / "participants_features.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    y_age = meta.loc[ids, "age"].astype(float).to_numpy()
    y_sex = (meta.loc[ids, "sex"].astype(str) == st["positive_class"]).to_numpy(float)

    test_ids = pd.read_csv(in04 / "test_set.tsv", sep="\t", dtype={"participant_id": str})["participant_id"]
    te = np.array([pos[i] for i in test_ids])
    subsets = pd.read_csv(in04 / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])

    res = []
    for s in subsets.itertuples():
        tr = np.array([pos[i] for i in s.participant_ids.split(";")])
        for target, y in (("age", y_age), ("sex", y_sex)):
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X[tr], y[tr])
            pred = model.predict(X[te])
            row = {"target": target, "n": s.n, "resample": s.resample,
                   "alpha": float(model[-1].alpha_), "collapse": float(model[-1].alpha_) >= thr}
            if target == "age":
                row.update(mae=float(np.mean(np.abs(y[te] - pred))),
                           r2=float(1 - np.sum((y[te] - pred) ** 2) / np.sum((y[te] - y[te].mean()) ** 2)))
            else:
                row.update(auc=auc(y[te], pred), balanced_accuracy=balanced_accuracy(y[te], pred, y[tr].mean()))
            res.append(row)
        if s.Index % 100 == 0:
            print(f"  {s.Index + 1} of {len(subsets)} subsets")
    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    rows = []
    for (target, n), g in res.groupby(["target", "n"]):
        col = "mae" if target == "age" else "auc"
        rows.append({"target": target, "n": n, "metric": col, "mean": g[col].mean(), "sd": g[col].std(ddof=1),
                     "p2_5": g[col].quantile(.025), "p97_5": g[col].quantile(.975),
                     "share_collapse": g["collapse"].mean()})
    pd.DataFrame(rows).to_csv(out / "summary.tsv", sep="\t", index=False, lineterminator="\n")

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m03["feature_file_sha256"],
                           "feature_index_sha256": sha256_file(in03 / "feature_index.tsv"),
                           "subsets04_sha256": sha256_file(in04 / "subsets.tsv"),
                           "test_set_sha256": sha256_file(in04 / "test_set.tsv")},
                   extra={"channels": cv["channels"], "n_features": int(X.shape[1]), "n_test": int(len(te))})
    print(f"Wrote {out}: {X.shape[1]} features")


if __name__ == "__main__":
    main()

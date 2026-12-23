r"""16_learning_curves_cov.py

Learning curves of the filterbank covariance model (decision D046) for age and sex, on exactly the
training subsets and fixed test set of script 04, with the same ridge pipeline (standardization and
RidgeCV with efficient leave one out). Directly paired with scripts 04 (age, spectra) and 10 (sex,
spectra): same people in every (N, resample).

Inputs : outputs/15_features_rest_cov/ and its feature file; outputs/04_learning_curves_ridge/
Outputs: outputs/16_learning_curves_cov/
  results.tsv   per (target, N, resample): MAE and R2 (age) or AUC and balanced accuracy (sex),
                chosen strength, collapse flag
  summary.tsv   per (target, N): mean, SD, 2.5 and 97.5 percentiles
  learning_curve_cov.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\16_learning_curves_cov.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc, balanced_accuracy  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    p1, td, st = cfg["paper1"], cfg["task_diversity"], cfg["sex_target"]
    out = output_dir(__file__, args.out_root)
    in15 = REPO_ROOT / args.in_root / "15_features_rest_cov"
    in04 = REPO_ROOT / args.in_root / "04_learning_curves_ridge"
    m15 = json.loads((in15 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m15["feature_file"]
    if sha256_file(feat_file) != m15["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 15; rerun 15.")
    z = np.load(feat_file)
    X, ids = z["X"].astype(np.float64), z["participant_id"]
    pos = {pid: i for i, pid in enumerate(ids)}
    meta = pd.read_csv(in15 / "participants_features.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    y_age = meta.loc[ids, "age"].astype(float).to_numpy()
    y_sex = (meta.loc[ids, "sex"].astype(str) == st["positive_class"]).to_numpy(float)

    test_ids = pd.read_csv(in04 / "test_set.tsv", sep="\t", dtype={"participant_id": str})["participant_id"]
    missing_test = [i for i in test_ids if i not in pos]
    te = np.array([pos[i] for i in test_ids if i in pos])
    subsets = pd.read_csv(in04 / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])

    res, n_dropped = [], 0
    for s in subsets.itertuples():
        tr_ids = [i for i in s.participant_ids.split(";") if i in pos]
        n_dropped += s.n - len(tr_ids)
        tr = np.array([pos[i] for i in tr_ids])
        for target, y in (("age", y_age), ("sex", y_sex)):
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X[tr], y[tr])
            pred = model.predict(X[te])
            row = {"target": target, "n": s.n, "resample": s.resample, "n_train_used": len(tr),
                   "alpha": float(model[-1].alpha_), "collapse": float(model[-1].alpha_) >= thr}
            if target == "age":
                row.update(mae=float(np.mean(np.abs(y[te] - pred))),
                           r2=float(1 - np.sum((y[te] - pred) ** 2) / np.sum((y[te] - y[te].mean()) ** 2)))
            else:
                row.update(auc=auc(y[te], pred), balanced_accuracy=balanced_accuracy(y[te], pred, y[tr].mean()))
            res.append(row)
    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    rows = []
    for (target, n), g in res.groupby(["target", "n"]):
        col = "mae" if target == "age" else "auc"
        rows.append({"target": target, "n": n, "metric": col, "mean": g[col].mean(), "sd": g[col].std(ddof=1),
                     "p2_5": g[col].quantile(.025), "p97_5": g[col].quantile(.975),
                     "share_collapse": g["collapse"].mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False, lineterminator="\n")

    grid = sorted(res["n"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, (target, col, lab) in zip(ax, [("age", "mae", "Test MAE (years)"), ("sex", "auc", "Test AUC (sex)")]):
        d = res[res["target"] == target]
        axi.scatter(d["n"], d[col], s=6, alpha=.25, color="grey", label="individual resamples")
        s_ = summ[summ["target"] == target]
        axi.plot(s_["n"], s_["mean"], "o-", color="black", label="mean (covariance model)")
        axi.fill_between(s_["n"], s_["p2_5"], s_["p97_5"], alpha=.2, color="black")
        axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
        axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"learning_curve_cov.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m15["feature_file_sha256"],
                           "subsets04_sha256": sha256_file(in04 / "subsets.tsv"),
                           "test_set_sha256": sha256_file(in04 / "test_set.tsv")},
                   extra={"n_test_used": int(len(te)), "test_ids_missing_features": missing_test,
                          "training_ids_dropped_total": int(n_dropped)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

r"""10_sex_learning_curves.py

Sex as a second target for the participant learning curve (decision D042). Exactly the training
subsets and the fixed test set of script 04 (read from its subsets.tsv and test_set.tsv), the same
features (script 03) and the same model family: standardization plus RidgeCV (efficient leave one
out) on the label coded 1 for the positive class (config sex_target) and 0 otherwise.

Metrics on the test set: AUC (threshold free, primary) and balanced accuracy with the threshold
set to the training prevalence of the positive class. Chance is 0.5 for both.

Inputs : outputs/03_features_rest_logpsd/, outputs/04_learning_curves_ridge/ (subsets, test set)
Outputs: outputs/10_sex_learning_curves/
  results.tsv   one row per (N, resample): AUC, balanced accuracy, chosen strength, collapse flag
  summary.tsv   per N: mean, SD, 2.5 and 97.5 percentiles, share of resamples with AUC at or below 0.5
  sex_learning_curve.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\10_sex_learning_curves.py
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
    in03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd"
    in04 = REPO_ROOT / args.in_root / "04_learning_curves_ridge"

    m03 = json.loads((in03 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m03["feature_file"]
    if sha256_file(feat_file) != m03["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 03; rerun 03.")
    z = np.load(feat_file)
    X, ids = z["X"].astype(np.float64), z["participant_id"]
    pos = {pid: i for i, pid in enumerate(ids)}
    meta = pd.read_csv(in03 / "participants_features.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    y = (meta.loc[ids, "sex"].astype(str) == st["positive_class"]).to_numpy(float)

    test_ids = pd.read_csv(in04 / "test_set.tsv", sep="\t", dtype={"participant_id": str})["participant_id"]
    te = np.array([pos[i] for i in test_ids])
    subsets = pd.read_csv(in04 / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])

    res = []
    for s in subsets.itertuples():
        tr = np.array([pos[i] for i in s.participant_ids.split(";")])
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X[tr], y[tr])
        score = model.predict(X[te])
        res.append({"n": s.n, "resample": s.resample, "auc": auc(y[te], score),
                    "balanced_accuracy": balanced_accuracy(y[te], score, y[tr].mean()),
                    "train_prevalence": float(y[tr].mean()), "alpha": float(model[-1].alpha_),
                    "collapse": float(model[-1].alpha_) >= thr})
    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby("n")
    summ = pd.DataFrame({
        "auc_mean": g["auc"].mean(), "auc_sd": g["auc"].std(ddof=1),
        "auc_p2_5": g["auc"].quantile(.025), "auc_p97_5": g["auc"].quantile(.975),
        "bacc_mean": g["balanced_accuracy"].mean(), "bacc_sd": g["balanced_accuracy"].std(ddof=1),
        "share_auc_at_or_below_chance": g["auc"].apply(lambda x: float((x <= 0.5).mean())),
        "share_collapse": g["collapse"].mean(),
    })
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")

    grid = sorted(res["n"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, (col, lab) in zip(ax, [("auc", "Test AUC (sex)"), ("balanced_accuracy", "Test balanced accuracy (sex)")]):
        axi.scatter(res["n"], res[col], s=6, alpha=.25, color="grey", label="individual resamples")
        m = g[col].mean(); lo = g[col].quantile(.025); hi = g[col].quantile(.975)
        axi.plot(m.index, m, "o-", color="black", label="mean")
        axi.fill_between(m.index, lo, hi, alpha=.2, color="black", label="2.5 to 97.5 percentile")
        axi.axhline(0.5, ls="--", color="grey", label="chance")
        axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
        axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sex_learning_curve.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m03["feature_file_sha256"],
                           "subsets04_sha256": sha256_file(in04 / "subsets.tsv"),
                           "test_set_sha256": sha256_file(in04 / "test_set.tsv")},
                   extra={"positive_class": st["positive_class"], "n_test": int(len(te)),
                          "test_prevalence": float(y[te].mean())})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

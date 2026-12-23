r"""09_age_coverage_ridge.py

Age coverage and out of range prediction (decision D040). Training people are drawn only from an
age window (for example 10 to 17 years) and the model is tested on the full fixed test set of
script 04 (5 to 22 years). Compared with training across the full range at the same N, this shows
(1) how much error grows outside the training window, (2) the bias outside it (predictions pulled
toward the window), and (3) whether recruiting across the full range beats recruiting more people
in a narrow band.

Model and features as script 04: log spectral features of script 03, standardization and RidgeCV
(efficient leave one out) on the training subset only. Windows are [low, high) in years.

Inputs : outputs/03_features_rest_logpsd/ (participants and feature file), outputs/04_learning_curves_ridge/test_set.tsv
Outputs: outputs/09_age_coverage_ridge/
  results.tsv     one row per (window, N, resample): overall MAE and R2, MAE inside and outside the
                  window, MAE and mean signed error per test age band, chosen strength, collapse flag
  subsets.tsv     participant ids of every training subset
  summary.tsv     per (window, N): means and SDs
  band_summary.tsv  per (window, N, test band): mean MAE, mean signed error, test people in band
  age_coverage.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\09_age_coverage_ridge.py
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
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    ac, p1, td = cfg["age_coverage"], cfg["paper1"], cfg["task_diversity"]
    seed = int(cfg["seed"])
    out = output_dir(__file__, args.out_root)
    in03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd"
    f_test = REPO_ROOT / args.in_root / "04_learning_curves_ridge" / "test_set.tsv"

    m03 = json.loads((in03 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m03["feature_file"]
    if sha256_file(feat_file) != m03["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 03; rerun 03.")
    z = np.load(feat_file)
    X, ids = z["X"].astype(np.float64), z["participant_id"]
    meta = pd.read_csv(in03 / "participants_features.tsv", sep="\t", dtype={"participant_id": str})
    meta = meta.set_index("participant_id").loc[ids].reset_index()
    y = meta["age"].to_numpy(float)
    test_ids = set(pd.read_csv(f_test, sep="\t", dtype={"participant_id": str})["participant_id"])
    is_test = meta["participant_id"].isin(test_ids).to_numpy()
    idx_test, idx_pool = np.where(is_test)[0], np.where(~is_test)[0]
    yt = y[idx_test]

    edges = ac["test_bands"]
    band = pd.cut(yt, bins=edges, right=False, include_lowest=True)
    band_labels = [f"{lo}_{hi}" for lo, hi in zip(edges[:-1], edges[1:])]
    band_idx = {lab: np.where(band.codes == i)[0] for i, lab in enumerate(band_labels)}
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])

    res, subs = [], []
    for w_i, (w_name, (lo, hi)) in enumerate(ac["windows"].items()):
        pool_w = idx_pool[(y[idx_pool] >= lo) & (y[idx_pool] < hi)]
        inside = (yt >= lo) & (yt < hi)
        grid = [n for n in ac["n_grid"] if n <= len(pool_w)]
        print(f"Window {w_name} [{lo}, {hi}): pool {len(pool_w)}, test inside {int(inside.sum())}, N grid {grid}")
        for n in grid:
            for r in range(int(ac["n_resamples"])):
                tr = np.sort(rng_for(seed, 9, w_i, n, r).choice(pool_w, size=n, replace=False))
                model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X[tr], y[tr])
                pred = model.predict(X[idx_test])
                err = pred - yt
                row = {"window": w_name, "window_low": lo, "window_high": hi, "n": n, "resample": r,
                       "mae": float(np.mean(np.abs(err))),
                       "r2": float(1 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2)),
                       "mae_inside": float(np.mean(np.abs(err[inside]))) if inside.any() else np.nan,
                       "mae_outside": float(np.mean(np.abs(err[~inside]))) if (~inside).any() else np.nan,
                       "alpha": float(model[-1].alpha_), "collapse": float(model[-1].alpha_) >= thr,
                       "pred_min": float(pred.min()), "pred_max": float(pred.max())}
                for lab, bi in band_idx.items():
                    row[f"mae_{lab}"] = float(np.mean(np.abs(err[bi]))) if len(bi) else np.nan
                    row[f"bias_{lab}"] = float(np.mean(err[bi])) if len(bi) else np.nan
                res.append(row)
                subs.append({"window": w_name, "n": n, "resample": r,
                             "participant_ids": ";".join(meta["participant_id"].iloc[tr])})
            print(f"  {w_name} N = {n} done")

    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(subs).to_csv(out / "subsets.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby(["window", "n"])
    summ = pd.DataFrame({"mae_mean": g["mae"].mean(), "mae_sd": g["mae"].std(ddof=1),
                         "r2_mean": g["r2"].mean(), "mae_inside_mean": g["mae_inside"].mean(),
                         "mae_outside_mean": g["mae_outside"].mean(), "share_collapse": g["collapse"].mean(),
                         "pred_min_mean": g["pred_min"].mean(), "pred_max_mean": g["pred_max"].mean()})
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")
    rows = []
    for (w, n), gg in g:
        for lab, bi in band_idx.items():
            rows.append({"window": w, "n": n, "test_band": lab, "n_test_in_band": len(bi),
                         "mae_mean": gg[f"mae_{lab}"].mean(), "bias_mean": gg[f"bias_{lab}"].mean(),
                         "bias_sd": gg[f"bias_{lab}"].std(ddof=1)})
    bands = pd.DataFrame(rows)
    bands.to_csv(out / "band_summary.tsv", sep="\t", index=False, lineterminator="\n")

    windows = list(ac["windows"].keys())
    n_common = max(n for n in ac["n_grid"] if all(n in set(res.loc[res["window"] == w, "n"]) for w in windows))
    mids = [(lo + hi) / 2 for lo, hi in zip(edges[:-1], edges[1:])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for w in windows:
        s = summ.xs(w, level="window")
        lo, hi = ac["windows"][w]
        lab = f"{w} ({lo} to {hi} y)"
        ax[0].plot(s.index, s["mae_mean"], "o-", label=lab)
        b = bands[(bands["window"] == w) & (bands["n"] == n_common)]
        ax[1].plot(mids, b["mae_mean"], "o-", label=lab)
        ax[2].plot(mids, b["bias_mean"], "o-", label=lab)
    ax[0].set_xscale("log"); ax[0].set_xticks(ac["n_grid"]); ax[0].set_xticklabels([str(n) for n in ac["n_grid"]])
    ax[0].minorticks_off(); ax[0].set_xlabel("Training people (N)"); ax[0].set_ylabel("Test MAE, all ages (years)")
    ax[1].set_xlabel("Test age band (midpoint, years)"); ax[1].set_ylabel(f"Test MAE at N = {n_common} (years)")
    ax[2].axhline(0, color="grey", lw=.8); ax[2].set_xlabel("Test age band (midpoint, years)")
    ax[2].set_ylabel(f"Mean predicted minus true age at N = {n_common}")
    for axi in ax:
        axi.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"age_coverage.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m03["feature_file_sha256"],
                           "participants_features_sha256": sha256_file(in03 / "participants_features.tsv"),
                           "test_set_sha256": sha256_file(f_test)},
                   extra={"windows": ac["windows"], "n_common_for_bands": n_common,
                          "n_test_per_band": {k: len(v) for k, v in band_idx.items()}})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

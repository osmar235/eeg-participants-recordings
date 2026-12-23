r"""04_learning_curves_ridge.py

Paper 1 participant level learning curves for the baseline model (decisions D022 to D025):
standardization plus ridge regression of age on log spectral features (script 03), with the
regularization strength chosen on the training subset only (efficient leave one out, RidgeCV).

1. A fixed test set (about 600 participants) is drawn once, stratified by age quantile bin, sex,
   and release, with the project seed. It is never used for training.
2. For every N in the grid and every resample r, N participants are drawn without replacement
   from the training pool with a seed derived from (project seed, N, r). Identical draws are
   reused by later models (for example the deep network) so models are compared on the same people.
3. Each model is evaluated on the full fixed test set. A reference model that predicts the
   training subset's mean age is evaluated alongside.

Inputs : outputs/03_features_rest_logpsd/participants_features.tsv, feature file (hash checked)
Outputs: outputs/04_learning_curves_ridge/
  test_set.tsv            the fixed test participants
  subsets.tsv             participant ids of every (N, resample) training subset
  results.tsv             one row per (N, resample): MAE, R2, Pearson r, alpha, reference MAE
  summary.tsv             per N: mean, SD, 2.5 and 97.5 percentiles, marginal gain, overlap flag
  learning_curve.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\04_learning_curves_ridge.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import (REPO_ROOT, data_root, load_config, output_dir, sha256_file,  # noqa: E402
                                 write_manifest)


def subset_rng(seed: int, n: int, r: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, n, r]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where script 03 outputs are read from")
    args = ap.parse_args()

    cfg = load_config()
    p1 = cfg["paper1"]
    seed = int(cfg["seed"])
    out = output_dir(__file__, args.out_root)
    in03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd"

    import json
    m03 = json.loads((in03 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m03["feature_file"]
    if sha256_file(feat_file) != m03["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 03; rerun 03.")
    z = np.load(feat_file)
    X, ids = z["X"].astype(np.float64), z["participant_id"]
    meta = pd.read_csv(in03 / "participants_features.tsv", sep="\t", dtype={"participant_id": str})
    meta = meta.set_index("participant_id").loc[ids].reset_index()
    y = meta["age"].to_numpy(float)

    # 1. Fixed, stratified test set
    age_bin = pd.qcut(meta["age"], q=p1["test_age_bins"], labels=False, duplicates="drop").astype(str)
    sex, rel = meta["sex"].astype(str), meta["release"].astype(str)
    # Finest stratum with at least 2 members: age|sex|release, then age|sex, then age, then all
    levels = [age_bin + "|" + sex + "|" + rel, "a" + age_bin + "|" + sex, "b" + age_bin,
              pd.Series("all", index=meta.index)]
    strata = levels[0].copy()
    for coarser in levels[1:]:
        small = strata.map(strata.value_counts()) < 2
        if not small.any():
            break
        strata[small] = coarser[small]
    idx_all = np.arange(len(meta))
    idx_pool, idx_test = train_test_split(idx_all, test_size=int(p1["test_set_size"]),
                                          random_state=seed, stratify=strata)
    idx_pool, idx_test = np.sort(idx_pool), np.sort(idx_test)
    meta.iloc[idx_test][["participant_id", "release", "age", "sex"]].to_csv(
        out / "test_set.tsv", sep="\t", index=False, lineterminator="\n")
    pool_n = len(idx_pool)

    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    grid = [n for n in p1["n_grid"] if n <= pool_n]

    res, subs = [], []
    for n in grid:
        for r in range(int(p1["n_resamples"])):
            tr = np.sort(subset_rng(seed, n, r).choice(idx_pool, size=n, replace=False))
            subs.append({"n": n, "resample": r,
                         "participant_ids": ";".join(meta["participant_id"].iloc[tr])})
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
            model.fit(X[tr], y[tr])
            pred = model.predict(X[idx_test])
            yt = y[idx_test]
            ref = np.full_like(yt, y[tr].mean())
            res.append({"n": n, "resample": r,
                        "mae": mean_absolute_error(yt, pred), "r2": r2_score(yt, pred),
                        "pearson_r": float(np.corrcoef(yt, pred)[0, 1]),
                        "alpha": float(model[-1].alpha_),
                        "alpha_at_grid_edge": bool(model[-1].alpha_ in (alphas[0], alphas[-1])),
                        "mae_reference_mean": mean_absolute_error(yt, ref),
                        "train_age_mean": float(y[tr].mean())})
        print(f"  N = {n} done")

    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(subs).to_csv(out / "subsets.tsv", sep="\t", index=False, lineterminator="\n")

    g = res.groupby("n")
    summ = pd.DataFrame({
        "mae_mean": g["mae"].mean(), "mae_sd": g["mae"].std(ddof=1),
        "mae_p2_5": g["mae"].quantile(.025), "mae_p97_5": g["mae"].quantile(.975),
        "r2_mean": g["r2"].mean(), "r2_sd": g["r2"].std(ddof=1),
        "r2_p2_5": g["r2"].quantile(.025), "r2_p97_5": g["r2"].quantile(.975),
        "mae_reference_mean": g["mae_reference_mean"].mean(),
        "share_alpha_at_grid_edge": g["alpha_at_grid_edge"].mean(),
    })
    summ["mae_gain_per_100_participants"] = (-summ["mae_mean"].diff()
                                             / summ.index.to_series().diff() * 100)
    summ["expected_overlap_fraction"] = summ.index / pool_n
    summ["overlap_flag"] = summ.index > pool_n / 2
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, (col, lab) in zip(ax, [("mae", "Test MAE (years)"), ("r2", "Test R\u00b2")]):
        axi.scatter(res["n"], res[col], s=6, alpha=.25, color="grey", label="individual resamples")
        axi.plot(summ.index, summ[f"{col}_mean"], "o-", color="black", label="mean")
        axi.fill_between(summ.index, summ[f"{col}_p2_5"], summ[f"{col}_p97_5"], alpha=.2,
                         color="black", label="2.5 to 97.5 percentile")
        axi.set_xscale("log"); axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab)
        axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
    ax[0].axhline(summ["mae_reference_mean"].mean(), ls="--", color="grey", label="predict training mean")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"learning_curve.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m03["feature_file_sha256"],
                           "participants_features_sha256": sha256_file(in03 / "participants_features.tsv"),
                           "script03_git_commit": m03.get("git_commit")},
                   extra={"n_participants": len(meta), "n_test": len(idx_test), "n_pool": pool_n,
                          "n_grid_used": grid})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

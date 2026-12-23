r"""07_task_diversity_measurement.py

Question (b) of the merged paper (D029): if test people also provide the same tasks as the
training people, does averaging the predictions over their recordings improve accuracy?

Uses exactly the training sets of script 06 (read from its subsets.tsv) and the same two task
alignments (D036). The test people are those of the fixed test set (script 04) who have every task
of the tier. For each training set two predictions are scored on these people:
  rest_only : prediction from the resting state recording alone (question (a) on this subset)
  averaged  : mean of the predictions from all recordings of the training task set
The difference isolates the measurement side gain at identical training data.
Also records the collapse indicators of D037 for every fit.

Inputs : outputs/05_features_tasks_logpsd/ and its feature file; outputs/06_task_diversity_ridge/subsets.tsv
Outputs: outputs/07_task_diversity_measurement/
  results.tsv    one row per (alignment, N, resample, K): MAE and R2 for rest_only and averaged,
                 chosen ridge strength, collapse flags
  summary.tsv    per (alignment, N, K): means, SDs, paired gain of averaging with its SE
  measurement.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\07_task_diversity_measurement.py
Runtime: similar to script 06 (about an hour).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402
from physioml.ridge import fit_predict  # noqa: E402


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def scores(y, pred):
    return (float(np.mean(np.abs(y - pred))),
            float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where outputs of scripts 05 and 06 are read from")
    args = ap.parse_args()

    cfg = load_config()
    td, p1 = cfg["task_diversity"], cfg["paper1"]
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
    pool_tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str})
    subsets = pd.read_csv(in06 / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    age = pool_tab.set_index("participant_id")["age"].astype(float)

    onehot = np.stack([(rec["task"] == t).to_numpy(float) for t in tasks], axis=1)
    X = np.hstack([Xraw, onehot])
    row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}

    is_test = pool_tab["in_test_set"].astype(str) == "True"
    all_tasks = pool_tab["all_tier_tasks"].astype(str) == "True"
    test_ids = sorted(pool_tab.loc[is_test & all_tasks, "participant_id"])
    yte = age.loc[test_ids].to_numpy()
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    print(f"Test people with every tier task: {len(test_ids)}; training sets: {len(subsets)}")

    res = []
    for s in subsets.itertuples():
        people = s.participant_ids.split(";")
        use = s.tasks.split(";")
        keys = [(i, t) for i in people for t in use]
        idx = [row_of[k] for k in keys]
        grp = np.array([i for i, _ in keys])
        tsk = np.array([t for _, t in keys])
        ytr = age.loc[grp].to_numpy()
        te_keys = [(i, t) for i in test_ids for t in use]
        te_idx = [row_of[k] for k in te_keys]
        te_tsk = np.array([t for _, t in te_keys])
        for align in td["alignments"]:
            if align == "indicator":
                Xtr_a, Xte_a = X[idx], X[te_idx]
            else:
                Xtr_a, Xte_a = Xraw[idx].copy(), Xraw[te_idx].copy()
                for t in use:
                    sel, sel_te = tsk == t, te_tsk == t
                    mu_t, sd_t = Xtr_a[sel].mean(axis=0), Xtr_a[sel].std(axis=0)
                    sd_t[sd_t == 0] = 1.0
                    Xtr_a[sel] = (Xtr_a[sel] - mu_t) / sd_t
                    Xte_a[sel_te] = (Xte_a[sel_te] - mu_t) / sd_t
            pred, alpha, _ = fit_predict(Xtr_a, ytr, grp, Xte_a, alphas, int(td["inner_folds"]),
                                         rng_for(seed, 6, s.n, s.resample, s.k, 1))
            P = pred.reshape(len(test_ids), len(use))           # people x tasks, in te_keys order
            rest = P[:, use.index("RestingState")]
            avg = P.mean(axis=1)
            mae_r, r2_r = scores(yte, rest)
            mae_a, r2_a = scores(yte, avg)
            res.append({"alignment": align, "n": s.n, "resample": s.resample, "k": s.k, "tasks": s.tasks,
                        "mae_rest_only": mae_r, "r2_rest_only": r2_r, "mae_averaged": mae_a, "r2_averaged": r2_a,
                        "alpha": alpha,
                        "collapse_alpha": alpha >= float(td["collapse_alpha"]),
                        "pred_sd_ratio": float(np.std(rest) / np.std(yte)),
                        "collapse_pred": float(np.std(rest) / np.std(yte)) < float(td["collapse_pred_sd_ratio"])})
        if s.Index % 200 == 0:
            print(f"  {s.Index + 1} of {len(subsets)} training sets")

    res = pd.DataFrame(res)
    res["gain_averaging"] = res["mae_rest_only"] - res["mae_averaged"]
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby(["alignment", "n", "k"])
    summ = pd.DataFrame({
        "mae_rest_only_mean": g["mae_rest_only"].mean(), "mae_rest_only_sd": g["mae_rest_only"].std(ddof=1),
        "mae_averaged_mean": g["mae_averaged"].mean(), "mae_averaged_sd": g["mae_averaged"].std(ddof=1),
        "gain_averaging_mean": g["gain_averaging"].mean(),
        "gain_averaging_se": g["gain_averaging"].std(ddof=1) / np.sqrt(g.size()),
        "share_collapse_alpha": g["collapse_alpha"].mean(), "share_collapse_pred": g["collapse_pred"].mean(),
    })
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")

    al = td["alignments"]
    grid = sorted(res["n"].unique())
    fig, ax = plt.subplots(1, len(al), figsize=(5 * len(al), 4), squeeze=False)
    for j, a_name in enumerate(al):
        for k in td["k_grid"]:
            s = summ.xs((a_name, k), level=("alignment", "k"))
            lab = "rest only" if k == 1 else f"rest + {k - 1} task{'s' if k > 2 else ''}, averaged"
            ax[0, j].plot(s.index, s["mae_averaged_mean"], "o-", label=lab)
        ax[0, j].set_xscale("log"); ax[0, j].set_xticks(grid)
        ax[0, j].set_xticklabels([str(n) for n in grid]); ax[0, j].minorticks_off()
        ax[0, j].set_xlabel("Training people (N)"); ax[0, j].set_ylabel("Test MAE (years)")
        ax[0, j].set_title(f"test people provide the same tasks; alignment: {a_name}", fontsize=9)
        ax[0, j].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"measurement.{ext}", dpi=200)

    m06 = json.loads((in06 / "run_manifest.json").read_text(encoding="utf-8"))
    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m05["feature_file_sha256"],
                           "subsets06_sha256": sha256_file(in06 / "subsets.tsv"),
                           "task_pool_sha256": sha256_file(in05 / "task_pool.tsv"),
                           "script06_git_commit": m06.get("git_commit")},
                   extra={"n_test_all_tasks": len(test_ids), "n_training_sets": int(len(subsets))})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

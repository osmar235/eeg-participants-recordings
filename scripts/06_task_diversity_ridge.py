r"""06_task_diversity_ridge.py

Question (a) of the merged paper (D029): does adding task recordings from the people already in
training substitute for recruiting more people, when each new test person provides resting state
only? Decisions D030 to D035.

For every number of training people N and resample r, one set of N people is drawn from the
training pool (people outside the fixed test set with every task of the tier). For each number of
tasks per person K, the same people contribute resting state plus K minus 1 other tasks drawn at
random, so K is compared on identical people (paired design). Ridge regression of age on the
shared features (script 05) plus a task indicator, with the regularization chosen by cross
validation grouped by person. Evaluation on the resting state recordings of the fixed test set
(script 04). Training minutes are recorded for the matched budget analysis (D030).

Inputs : outputs/05_features_tasks_logpsd/ (recordings, task_pool, manifest) and its feature file
Outputs: outputs/06_task_diversity_ridge/
  subsets.tsv     people and tasks of every (N, resample, K) training set
  results.tsv     one row per (N, resample, K): MAE, R2, Pearson r, alpha, minutes, reference MAE
  summary.tsv     per (N, K): mean, SD and 2.5 and 97.5 percentiles of MAE and R2, minutes
  task_diversity.png/.pdf   MAE against N and against training minutes, one line per K
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\06_task_diversity_ridge.py
Two task alignments are run on identical subsets (D036): "indicator" (shared standardization plus a
task indicator, D034) and "taskwise_z" (every feature z scored within each task over the training
rows; test resting state rows use the training resting state statistics).
Runtime: roughly one to two hours on a laptop for the full Tier 1 grid.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where script 05 outputs are read from")
    args = ap.parse_args()

    cfg = load_config()
    td, p1 = cfg["task_diversity"], cfg["paper1"]
    seed = int(cfg["seed"])
    tasks = td["tiers"][td["tier"]]
    others = [t for t in tasks if t != "RestingState"]
    out = output_dir(__file__, args.out_root)
    in05 = REPO_ROOT / args.in_root / "05_features_tasks_logpsd"

    m05 = json.loads((in05 / "run_manifest.json").read_text(encoding="utf-8"))
    feat_file = data_root() / m05["feature_file"]
    if sha256_file(feat_file) != m05["feature_file_sha256"]:
        raise RuntimeError("Feature file does not match the hash recorded by script 05; rerun 05.")
    z = np.load(feat_file)
    Xraw = z["X"].astype(np.float64)
    rec = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    pool_tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str})
    age = pool_tab.set_index("participant_id")["age"].astype(float)

    # Task indicator columns appended to the spectral features (D034)
    onehot = np.stack([(rec["task"] == t).to_numpy(float) for t in tasks], axis=1)
    X = np.hstack([Xraw, onehot])
    row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
    minutes_of = {(r.participant_id, r.task): r.seconds / 60 for r in rec.itertuples()}

    test_ids = pool_tab.loc[pool_tab["in_test_set"].astype(str) == "True", "participant_id"]
    test_ids = [i for i in test_ids if (i, "RestingState") in row_of]
    Xte = X[[row_of[(i, "RestingState")] for i in test_ids]]
    yte = age.loc[test_ids].to_numpy()
    pool = np.array(sorted(pool_tab.loc[(pool_tab["all_tier_tasks"].astype(str) == "True")
                                        & (pool_tab["in_test_set"].astype(str) != "True"), "participant_id"]))
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    grid = [n for n in td["n_grid"] if n <= len(pool)]
    print(f"Pool {len(pool)} people, test {len(test_ids)} people, N grid {grid}")

    res, subs = [], []
    for n in grid:
        for r in range(int(td["n_resamples"])):
            people = np.sort(rng_for(seed, 6, n, r).choice(pool, size=n, replace=False))
            for k in td["k_grid"]:
                extra = list(rng_for(seed, 6, n, r, k).choice(others, size=k - 1, replace=False)) if k > 1 else []
                use = ["RestingState"] + sorted(extra)
                keys = [(i, t) for i in people for t in use]
                idx = [row_of[key] for key in keys]
                grp = np.array([i for i, _ in keys])
                tsk = np.array([t for _, t in keys])
                ytr = age.loc[grp].to_numpy()
                ref = np.full_like(yte, age.loc[people].mean())
                for align in td["alignments"]:
                    if align == "indicator":
                        Xtr_a, Xte_a = X[idx], Xte
                    else:  # taskwise_z: z-score every feature within each task over the training rows
                        Xtr_a, Xte_a = Xraw[idx].copy(), Xte[:, :Xraw.shape[1]].copy()
                        for t in use:
                            sel = tsk == t
                            mu_t, sd_t = Xtr_a[sel].mean(axis=0), Xtr_a[sel].std(axis=0)
                            sd_t[sd_t == 0] = 1.0
                            Xtr_a[sel] = (Xtr_a[sel] - mu_t) / sd_t
                            if t == "RestingState":
                                Xte_a = (Xte_a - mu_t) / sd_t
                    pred, alpha, _ = fit_predict(Xtr_a, ytr, grp, Xte_a, alphas, int(td["inner_folds"]),
                                                 rng_for(seed, 6, n, r, k, 1))
                    res.append({"n": n, "resample": r, "k": k, "alignment": align, "tasks": ";".join(use),
                                "n_rows": len(idx),
                                "train_minutes": float(sum(minutes_of[key] for key in keys)),
                                "mae": float(np.mean(np.abs(yte - pred))),
                                "r2": float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2)),
                                "pearson_r": float(np.corrcoef(yte, pred)[0, 1]),
                                "alpha": alpha, "alpha_at_grid_edge": alpha in (alphas[0], alphas[-1]),
                                "mae_reference_mean": float(np.mean(np.abs(yte - ref)))})
                subs.append({"n": n, "resample": r, "k": k, "tasks": ";".join(use),
                             "participant_ids": ";".join(people)})
        print(f"  N = {n} done")

    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(subs).to_csv(out / "subsets.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby(["alignment", "n", "k"])
    summ = pd.DataFrame({
        "mae_mean": g["mae"].mean(), "mae_sd": g["mae"].std(ddof=1),
        "mae_p2_5": g["mae"].quantile(.025), "mae_p97_5": g["mae"].quantile(.975),
        "r2_mean": g["r2"].mean(), "r2_sd": g["r2"].std(ddof=1),
        "train_minutes_mean": g["train_minutes"].mean(),
        "share_alpha_at_grid_edge": g["alpha_at_grid_edge"].mean(),
        "mae_reference_mean": g["mae_reference_mean"].mean(),
    })
    summ["overlap_flag"] = summ.index.get_level_values("n") > len(pool) / 2
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")

    al = td["alignments"]
    fig, ax = plt.subplots(len(al), 2, figsize=(10, 4 * len(al)), squeeze=False)
    for row, a_name in enumerate(al):
        for k in td["k_grid"]:
            s = summ.xs((a_name, k), level=("alignment", "k"))
            lab = "rest only" if k == 1 else f"rest + {k - 1} task{'s' if k > 2 else ''}"
            ax[row, 0].plot(s.index, s["mae_mean"], "o-", label=lab)
            ax[row, 0].fill_between(s.index, s["mae_p2_5"], s["mae_p97_5"], alpha=.12)
            ax[row, 1].plot(s["train_minutes_mean"], s["mae_mean"], "o-", label=lab)
        for axi, xl in zip(ax[row], ["Training people (N)", "Training EEG minutes"]):
            axi.set_xscale("log"); axi.set_xlabel(xl)
            axi.set_ylabel("Test MAE on resting state (years)"); axi.set_title(f"task alignment: {a_name}", fontsize=9)
        ax[row, 0].set_xticks(grid); ax[row, 0].set_xticklabels([str(n) for n in grid]); ax[row, 0].minorticks_off()
        ax[row, 0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"task_diversity.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m05["feature_file_sha256"],
                           "recordings_sha256": sha256_file(in05 / "recordings.tsv"),
                           "task_pool_sha256": sha256_file(in05 / "task_pool.tsv"),
                           "script05_git_commit": m05.get("git_commit")},
                   extra={"tier": td["tier"], "n_pool": int(len(pool)), "n_test": len(test_ids),
                          "n_grid_used": grid, "k_grid": td["k_grid"], "alignments": td["alignments"]})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

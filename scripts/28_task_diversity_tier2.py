r"""28_task_diversity_tier2.py

Task diversity experiment on the Tier 2 task pool (decisions D032, D062): resting state, the four
movies and the two active tasks (surroundSupp, contrastChangeDetection), with the ridge pipeline of
scripts 06, 07 and 11 (shared features of D034 plus a task indicator, regularization chosen by
cross validation grouped by person, D031), for age and sex.

Training people: people outside the fixed test set with all seven recordings. For every N and
resample one set of people is drawn and used in every design (paired):
  random   resting state plus K minus 1 tasks drawn at random from the other six (config tier2.k_grid)
  passive  resting state plus two of the four movies, drawn at random   (K = config tier2.fixed_k)
  active   resting state plus both active tasks                         (same K)
Evaluation as in scripts 06, 07 and 11: (a) the fixed test set on resting state; (b) test people
with all seven recordings, resting state alone and the average over the training set's tasks.

Inputs : outputs/05_features_tasks_logpsd/ (recordings, task_pool, manifest) and its feature file;
         outputs/27_features_active_tasks/ (recordings, manifest) and its feature file
Outputs: outputs/28_task_diversity_tier2/
  results.tsv   one row per (design, target, N, resample, K)
  subsets.tsv   people and tasks of every training set
  summary.tsv   per (design, target, N, K): means and SDs
  task_diversity_tier2.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\28_task_diversity_tier2.py
Runtime: roughly two to three hours (4,200 ridge fits). Smoke tests only: --smoke (N 25 and 50, 2 resamples).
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
from physioml.metrics import auc, balanced_accuracy  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402
from physioml.ridge import fit_predict  # noqa: E402

def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def load_features(manifest_dir: Path, name: str):
    m = json.loads((manifest_dir / "run_manifest.json").read_text(encoding="utf-8"))
    f = REPO_ROOT / m["feature_file_repo"] if "feature_file_repo" in m else data_root() / m["feature_file"]
    if sha256_file(f) != m["feature_file_sha256"]:
        raise RuntimeError(f"Feature file does not match the hash recorded by script {name}; rerun it.")
    z = np.load(f)
    return z["X"].astype(np.float64), m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    t2, td, p1, st = cfg["tier2"], cfg["task_diversity"], cfg["paper1"], cfg["sex_target"]
    seed = int(cfg["seed"])
    tasks = list(t2["tasks"])
    movies, active = list(td["movie_tasks"]), list(t2["active_tasks"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    in05, in27 = root / "05_features_tasks_logpsd", root / "27_features_active_tasks"

    X05, m05 = load_features(in05, "05")
    X27, m27 = load_features(in27, "27")
    r05 = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    r27 = pd.read_csv(in27 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    r05 = r05[r05["task"].isin(tasks)]
    r27 = r27.assign(row=r27["row"] + len(X05))
    rec = pd.concat([r05, r27], ignore_index=True)
    Xraw = np.vstack([X05, X27])
    onehot = np.zeros((len(Xraw), len(tasks)))
    for t_i, t in enumerate(tasks):
        onehot[rec.loc[rec["task"] == t, "row"].to_numpy(), t_i] = 1.0
    X = np.hstack([Xraw, onehot])          # alignment "indicator" (D034, D036)
    row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
    minutes_of = {(r.participant_id, r.task): r.seconds / 60 for r in rec.itertuples()}

    tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    is_test = tab["in_test_set"].astype(str) == "True"
    has_all = pd.Series({i: all((i, t) in row_of for t in tasks) for i in tab.index})
    pool = np.array(sorted(tab.index[~is_test & has_all]))
    test_a = sorted(i for i in tab.index[is_test] if (i, "RestingState") in row_of)
    test_b = sorted(tab.index[is_test & has_all])
    y = {"age": tab["age"].astype(float), "sex": (tab["sex"].astype(str) == st["positive_class"]).astype(float)}
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])
    n_res = 2 if args.smoke else int(t2["n_resamples"])
    grid = [n for n in t2["n_grid"] if n <= len(pool) and (not args.smoke or n <= 50)]
    print(f"Pool {len(pool)} people, test (a) {len(test_a)}, test (b) {len(test_b)}, N grid {grid}")

    res, subs = [], []
    for n in grid:
        for r in range(n_res):
            people = np.sort(rng_for(seed, 28, n, r).choice(pool, size=n, replace=False))
            sets = []
            for k in t2["k_grid"]:
                extra = list(rng_for(seed, 28, n, r, k).choice(tasks[1:], size=k - 1, replace=False)) if k > 1 else []
                sets.append(("random", k, ["RestingState"] + sorted(extra)))
            fk = int(t2["fixed_k"])
            sets.append(("passive", fk, ["RestingState"] + sorted(rng_for(seed, 28, n, r, 1001).choice(
                movies, size=fk - 1, replace=False))))
            sets.append(("active", fk, ["RestingState"] + sorted(active)))
            for design, k, use in sets:
                keys = [(i, t) for i in people for t in use]
                idx = [row_of[kk] for kk in keys]
                grp = np.array([i for i, _ in keys])
                te_keys = [(i, "RestingState") for i in test_a] + [(i, t) for i in test_b for t in use]
                Xte = X[[row_of[kk] for kk in te_keys]]
                minutes = float(sum(minutes_of[kk] for kk in keys))
                for target in ("age", "sex"):
                    yt = y[target]
                    pred, alpha, _ = fit_predict(X[idx], yt.loc[grp].to_numpy(), grp, Xte, alphas, int(td["inner_folds"]),
                                                 rng_for(seed, 28, n, r, 1))   # same folds for every design and K
                    pa = pred[:len(test_a)]
                    P = pred[len(test_a):].reshape(len(test_b), len(use))
                    rest_b, avg_b = P[:, use.index("RestingState")], P.mean(axis=1)
                    ya, yb = yt.loc[test_a].to_numpy(), yt.loc[test_b].to_numpy()
                    row = {"design": design, "target": target, "n": n, "resample": r, "k": k, "tasks": ";".join(use),
                           "n_rows": len(idx), "train_minutes": minutes, "alpha": alpha, "collapse": alpha >= thr}
                    if target == "age":
                        row.update(metric_a=float(np.mean(np.abs(ya - pa))),
                                   r2_a=float(1 - np.sum((ya - pa) ** 2) / np.sum((ya - ya.mean()) ** 2)),
                                   metric_b_rest_only=float(np.mean(np.abs(yb - rest_b))),
                                   metric_b_averaged=float(np.mean(np.abs(yb - avg_b))))
                    else:
                        prev = float(yt.loc[grp].mean())
                        row.update(metric_a=auc(ya, pa), bacc_a=balanced_accuracy(ya, pa, prev),
                                   metric_b_rest_only=auc(yb, rest_b), metric_b_averaged=auc(yb, avg_b))
                    res.append(row)
                subs.append({"design": design, "n": n, "resample": r, "k": k, "tasks": ";".join(use),
                             "participant_ids": ";".join(people)})
        print(f"  N = {n} done")

    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(subs).to_csv(out / "subsets.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby(["design", "target", "n", "k"])
    summ = pd.DataFrame({"metric": g["target"].first().map({"age": "mae", "sex": "auc"}),
                         "a_mean": g["metric_a"].mean(), "a_sd": g["metric_a"].std(ddof=1),
                         "b_rest_only_mean": g["metric_b_rest_only"].mean(),
                         "b_averaged_mean": g["metric_b_averaged"].mean(), "b_averaged_sd": g["metric_b_averaged"].std(ddof=1),
                         "train_minutes_mean": g["train_minutes"].mean(), "share_collapse": g["collapse"].mean(),
                         "n_resamples": g["metric_a"].size()}).reset_index()
    summ["overlap_flag"] = summ["n"] > len(pool) / 2
    summ.to_csv(out / "summary.tsv", sep="\t", index=False, lineterminator="\n")

    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for i, (target, lab) in enumerate([("age", "Test MAE (years)"), ("sex", "Test AUC (sex)")]):
        s = summ[summ["target"] == target]
        for k, sk in s[s["design"] == "random"].groupby("k"):
            ax[i, 0].plot(sk["n"], sk["a_mean"], "o-", label="rest only" if k == 1 else f"rest + {k - 1}, random")
        for d in ("passive", "active"):
            sd = s[s["design"] == d]
            for j, col in enumerate(("a_mean", "b_averaged_mean")):
                ax[i, j].plot(sd["n"], sd[col], "s--", label=f"rest + 2 {'movies' if d == 'passive' else 'active tasks'}")
        for k, sk in s[s["design"] == "random"].groupby("k"):
            ax[i, 1].plot(sk["n"], sk["b_averaged_mean"], "o-", label="rest only" if k == 1 else f"rest + {k - 1}, random")
        for j, ttl in enumerate(("(a) test on resting state", "(b) test on the same tasks, averaged")):
            ax[i, j].set_xscale("log"); ax[i, j].set_xlabel("Training people (N)"); ax[i, j].set_ylabel(lab)
            ax[i, j].set_title(f"Tier 2, {ttl}", fontsize=9); ax[i, j].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"task_diversity_tier2.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file05_sha256": m05["feature_file_sha256"], "feature_file27_sha256": m27["feature_file_sha256"],
                           "recordings05_sha256": sha256_file(in05 / "recordings.tsv"),
                           "recordings27_sha256": sha256_file(in27 / "recordings.tsv"),
                           "task_pool05_sha256": sha256_file(in05 / "task_pool.tsv")},
                   extra={"tasks": tasks, "n_pool": int(len(pool)), "n_test_a": len(test_a), "n_test_b": len(test_b),
                          "n_grid_used": grid, "n_resamples": n_res, "smoke": args.smoke})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

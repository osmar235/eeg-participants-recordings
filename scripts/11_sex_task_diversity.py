r"""11_sex_task_diversity.py

Sex as a second target for the task diversity questions (decision D042). Exactly the training sets
of script 06 (its subsets.tsv), the shared features of script 05, both task alignments (D036) and
the same kernel ridge with person grouped selection of the regularization (D031), fitted to the
label coded 1 for the positive class (config sex_target) and 0 otherwise.

Each fit is scored on:
  (a) the resting state recordings of the full fixed test set (as script 06), and
  (b) the test people who have every tier task: resting state alone, and the average over the
      recordings of the training task set (as script 07).
Metrics: AUC (primary) and balanced accuracy (threshold = training prevalence).

Inputs : outputs/05_features_tasks_logpsd/ and its feature file; outputs/06_task_diversity_ridge/subsets.tsv
Outputs: outputs/11_sex_task_diversity/
  results.tsv               one row per (alignment, N, resample, K)
  summary.tsv               per (alignment, N, K): means and SDs
  paired_differences.tsv    question (a): K tasks minus rest only on identical people (AUC)
  protocol_comparison.tsv   question (b): K task protocol (averaged) minus rest only protocol (AUC)
  sex_task_diversity.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\11_sex_task_diversity.py
Runtime: similar to script 07 (about an hour).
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


def paired(res, col_k, col_base, base_filter_col):
    b = res[res["k"] == 1].set_index(["alignment", "n", "resample"])[col_base]
    rows = []
    for (al, n, k), g in res[res["k"] > 1].groupby(["alignment", "n", "k"]):
        gi = g.set_index(["alignment", "n", "resample"])
        d = gi[col_k].to_numpy() - b.loc[gi.index].to_numpy()
        rows.append({"alignment": al, "n": n, "k": k, "mean_diff_auc": float(d.mean()),
                     "se": float(d.std(ddof=1) / np.sqrt(len(d))), "p2_5": float(np.quantile(d, .025)),
                     "p97_5": float(np.quantile(d, .975)), "share_tasks_better": float((d > 0).mean()),
                     "n_resamples": len(d)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    td, p1, st = cfg["task_diversity"], cfg["paper1"], cfg["sex_target"]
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
    sex = (pool_tab.set_index("participant_id")["sex"].astype(str) == st["positive_class"]).astype(float)

    onehot = np.stack([(rec["task"] == t).to_numpy(float) for t in tasks], axis=1)
    X = np.hstack([Xraw, onehot])
    row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
    is_test = pool_tab["in_test_set"].astype(str) == "True"
    all_tasks = pool_tab["all_tier_tasks"].astype(str) == "True"
    test_a = sorted(i for i in pool_tab.loc[is_test, "participant_id"] if (i, "RestingState") in row_of)
    test_b = sorted(pool_tab.loc[is_test & all_tasks, "participant_id"])
    y_a, y_b = sex.loc[test_a].to_numpy(), sex.loc[test_b].to_numpy()
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    thr = float(td["collapse_alpha"])
    print(f"Test (a): {len(test_a)} people; test (b): {len(test_b)} people; training sets: {len(subsets)}")

    res = []
    for s in subsets.itertuples():
        people, use = s.participant_ids.split(";"), s.tasks.split(";")
        keys = [(i, t) for i in people for t in use]
        idx = [row_of[k] for k in keys]
        grp = np.array([i for i, _ in keys]); tsk = np.array([t for _, t in keys])
        ytr = sex.loc[grp].to_numpy()
        te_keys = [(i, "RestingState") for i in test_a] + [(i, t) for i in test_b for t in use]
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
                                         rng_for(seed, 11, s.n, s.resample, s.k, 1))
            pa = pred[:len(test_a)]
            P = pred[len(test_a):].reshape(len(test_b), len(use))
            rest_b, avg_b = P[:, use.index("RestingState")], P.mean(axis=1)
            prev = float(ytr.mean())
            res.append({"alignment": align, "n": s.n, "resample": s.resample, "k": s.k, "tasks": s.tasks,
                        "auc_a": auc(y_a, pa), "bacc_a": balanced_accuracy(y_a, pa, prev),
                        "auc_b_rest_only": auc(y_b, rest_b), "auc_b_averaged": auc(y_b, avg_b),
                        "bacc_b_averaged": balanced_accuracy(y_b, avg_b, prev),
                        "alpha": alpha, "collapse": alpha >= thr})
        if s.Index % 200 == 0:
            print(f"  {s.Index + 1} of {len(subsets)} training sets")

    res = pd.DataFrame(res)
    res.to_csv(out / "results.tsv", sep="\t", index=False, lineterminator="\n")
    g = res.groupby(["alignment", "n", "k"])
    summ = pd.DataFrame({"auc_a_mean": g["auc_a"].mean(), "auc_a_sd": g["auc_a"].std(ddof=1),
                         "bacc_a_mean": g["bacc_a"].mean(),
                         "auc_b_rest_only_mean": g["auc_b_rest_only"].mean(),
                         "auc_b_averaged_mean": g["auc_b_averaged"].mean(),
                         "share_collapse": g["collapse"].mean()})
    summ.to_csv(out / "summary.tsv", sep="\t", lineterminator="\n")
    paired(res, "auc_a", "auc_a", None).to_csv(out / "paired_differences.tsv", sep="\t", index=False, lineterminator="\n")
    paired(res, "auc_b_averaged", "auc_b_rest_only", None).to_csv(
        out / "protocol_comparison.tsv", sep="\t", index=False, lineterminator="\n")

    al = td["alignments"]
    grid = sorted(res["n"].unique())
    fig, ax = plt.subplots(len(al), 2, figsize=(10, 4 * len(al)), squeeze=False)
    for row, a_name in enumerate(al):
        for k in td["k_grid"]:
            s_ = summ.xs((a_name, k), level=("alignment", "k"))
            lab = "rest only" if k == 1 else f"rest + {k - 1} task{'s' if k > 2 else ''}"
            ax[row, 0].plot(s_.index, s_["auc_a_mean"], "o-", label=lab)
            ax[row, 1].plot(s_.index, s_["auc_b_averaged_mean"], "o-", label=lab + (", averaged" if k > 1 else ""))
        for j, ttl in enumerate(["(a) test on resting state", "(b) test people provide the same tasks"]):
            axi = ax[row, j]
            axi.axhline(0.5, ls="--", color="grey")
            axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
            axi.set_xlabel("Training people (N)"); axi.set_ylabel("Test AUC (sex)")
            axi.set_title(f"{ttl}; alignment: {a_name}", fontsize=9); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sex_task_diversity.{ext}", dpi=200)

    m06 = json.loads((in06 / "run_manifest.json").read_text(encoding="utf-8"))
    write_manifest(out, __file__, args.out_root,
                   inputs={"feature_file_sha256": m05["feature_file_sha256"],
                           "subsets06_sha256": sha256_file(in06 / "subsets.tsv"),
                           "task_pool_sha256": sha256_file(in05 / "task_pool.tsv"),
                           "script06_git_commit": m06.get("git_commit")},
                   extra={"positive_class": st["positive_class"], "n_test_a": len(test_a), "n_test_b": len(test_b)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

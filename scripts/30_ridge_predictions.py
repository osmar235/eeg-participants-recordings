r"""30_ridge_predictions.py

Refits the ridge task experiments of record and keeps every prediction for every test person, so
that the uncertainty of script 31 can resample test people as well as training sets (decision
D066). No new design: the training sets are read from the subsets of record and every fit uses the
same features, standardization, regularization grid and inner cross validation folds as the scripts
of record, so the summary metrics must reproduce them (checked here, reproduction_check.tsv).

Experiments
  tier1  training sets of script 06 (subsets.tsv), indicator alignment (D034, D036), age with the
         folds of scripts 06 and 07, sex with the folds of script 11
  tier2  training sets of script 28 (subsets.tsv; designs random, passive, active), age and sex with
         the folds of script 28
Every fit predicts
  set a  the resting state recording of every person of the fixed test set (question a)
  set b  every tier recording of the test people who have all tier recordings (question b; tasks
         outside the training task set are predicted too but are not used by script 31)

Inputs : outputs/05_features_tasks_logpsd/, outputs/27_features_active_tasks/ (tier2) and their
         feature files; outputs/06_task_diversity_ridge/subsets.tsv; outputs/28_task_diversity_tier2/subsets.tsv;
         for the reproduction check outputs 06, 07, 11 and 28 results.tsv
Outputs: outputs/30_ridge_predictions/
  fits.tsv                one row per fit: experiment, design, target, N, resample, K, tasks, alpha,
                          training minutes, mean test minutes per set b person for the K tasks,
                          row (row of the experiment's prediction matrix)
  keys_<experiment>.tsv   one row per column of the prediction matrix: set, participant, task, age, sex
  predictions_<experiment>.npz   P (fits x columns, float64)
  metrics.tsv             per fit: the metrics of record recomputed from P
  reproduction_check.tsv  largest absolute difference from the outputs of record, per quantity
  alpha_edges.tsv         where the chosen ridge strength fell (lower grid edge, interior, collapse at
                          or above config collapse_alpha, D037) and the test accuracy of each class,
                          for these fits and for the learning curves of scripts 04 and 10 (D066)
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\30_ridge_predictions.py
Runtime: roughly one to two hours for tier1 and two to three hours for tier2 on a laptop.
Smoke tests only: --smoke (N up to --smoke-max-n, default 50; resamples below --smoke-resamples,
default 2), written to sandbox only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402
from physioml.ridge import fit_predict  # noqa: E402


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def load_npz(manifest_dir: Path, name: str):
    m = json.loads((manifest_dir / "run_manifest.json").read_text(encoding="utf-8"))
    f = REPO_ROOT / m["feature_file_repo"] if "feature_file_repo" in m else data_root() / m["feature_file"]
    if sha256_file(f) != m["feature_file_sha256"]:
        raise RuntimeError(f"Feature file does not match the hash recorded by script {name}; rerun it.")
    with np.load(f) as z:
        return z["X"], m


def build_matrix(blocks, tasks):
    """Spectral features of every recording plus a task indicator (D034), float64 as in the scripts
    of record, filled in place to keep memory low. blocks: list of (float32 X, recordings table)."""
    n_rows, n_feat = sum(len(b[0]) for b in blocks), blocks[0][0].shape[1]
    X = np.zeros((n_rows, n_feat + len(tasks)))
    recs, off = [], 0
    for Xb, rb in blocks:
        X[off:off + len(Xb), :n_feat] = Xb
        recs.append(rb.assign(row=rb["row"] + off))
        off += len(Xb)
    rec = pd.concat(recs, ignore_index=True)
    rec = rec[rec["task"].isin(tasks)]
    for t_i, t in enumerate(tasks):
        X[rec.loc[rec["task"] == t, "row"].to_numpy(), n_feat + t_i] = 1.0
    return X, rec


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--experiments", nargs="+", default=["tier1", "tier2"], choices=["tier1", "tier2"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-max-n", type=int, default=50, help="sandbox only, with --smoke")
    ap.add_argument("--smoke-resamples", type=int, default=2, help="sandbox only, with --smoke")
    args = ap.parse_args()
    if args.smoke and Path(args.out_root).parts[0] == "outputs":
        raise RuntimeError("--smoke writes to sandbox only.")

    cfg = load_config()
    td, t2, p1, st = cfg["task_diversity"], cfg["tier2"], cfg["paper1"], cfg["sex_target"]
    seed = int(cfg["seed"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    in05, in27 = root / "05_features_tasks_logpsd", root / "27_features_active_tasks"
    a = p1["ridge_alphas"]
    alphas = np.logspace(a["log10_min"], a["log10_max"], a["n"])
    folds = int(td["inner_folds"])
    if cfg["figures"]["alignment"] != "indicator" or t2["alignment"] != "indicator":
        raise RuntimeError("Script 30 implements the indicator alignment only (D066).")

    X05, m05 = load_npz(in05, "05")
    r05 = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    is_test = tab["in_test_set"].astype(str) == "True"
    y_all = {"age": tab["age"].astype(float),
             "sex": (tab["sex"].astype(str) == st["positive_class"]).astype(float)}
    inputs = {"feature_file05_sha256": m05["feature_file_sha256"],
              "recordings05_sha256": sha256_file(in05 / "recordings.tsv"),
              "task_pool05_sha256": sha256_file(in05 / "task_pool.tsv")}

    fits, metrics, checks = [], [], []
    for exp in args.experiments:
        if exp == "tier1":
            tasks = list(td["tiers"]["tier1"])
            X, rec = build_matrix([(X05, r05)], tasks)
            subsets = pd.read_csv(root / "06_task_diversity_ridge" / "subsets.tsv", sep="\t",
                                  dtype={"participant_ids": str}).assign(design="random")
            fold_key = {"age": lambda s: rng_for(seed, 6, s.n, s.resample, s.k, 1),
                        "sex": lambda s: rng_for(seed, 11, s.n, s.resample, s.k, 1)}
            inputs["subsets06_sha256"] = sha256_file(root / "06_task_diversity_ridge" / "subsets.tsv")
        else:
            tasks = list(t2["tasks"])
            X27, m27 = load_npz(in27, "27")
            r27 = pd.read_csv(in27 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
            X, rec = build_matrix([(X05, r05), (X27, r27)], tasks)
            del X27
            subsets = pd.read_csv(root / "28_task_diversity_tier2" / "subsets.tsv", sep="\t",
                                  dtype={"participant_ids": str})
            fold_key = {"age": lambda s: rng_for(seed, 28, s.n, s.resample, 1),
                        "sex": lambda s: rng_for(seed, 28, s.n, s.resample, 1)}
            inputs.update({"feature_file27_sha256": m27["feature_file_sha256"],
                           "recordings27_sha256": sha256_file(in27 / "recordings.tsv"),
                           "subsets28_sha256": sha256_file(root / "28_task_diversity_tier2" / "subsets.tsv")})
        if args.smoke:
            subsets = subsets[(subsets["n"] <= args.smoke_max_n) & (subsets["resample"] < args.smoke_resamples)]
        row_of = {(r.participant_id, r.task): r.row for r in rec.itertuples()}
        min_of = {(r.participant_id, r.task): r.seconds / 60 for r in rec.itertuples()}
        has_all = pd.Series({i: all((i, t) in row_of for t in tasks) for i in tab.index})
        test_a = sorted(i for i in tab.index[is_test] if (i, "RestingState") in row_of)
        test_b = sorted(tab.index[is_test & has_all])
        te_keys = [("a", i, "RestingState") for i in test_a] + [("b", i, t) for i in test_b for t in tasks]
        keys = pd.DataFrame(te_keys, columns=["set", "participant_id", "task"])
        keys["age"] = y_all["age"].loc[keys["participant_id"]].to_numpy()
        keys["sex01"] = y_all["sex"].loc[keys["participant_id"]].to_numpy()
        keys["release"] = tab["release"].loc[keys["participant_id"]].to_numpy()
        keys.insert(0, "col", np.arange(len(keys)))
        keys.to_csv(out / f"keys_{exp}.tsv", sep="\t", index=False, lineterminator="\n")
        Xte = X[[row_of[(i, t)] for _, i, t in te_keys]]
        col_a = np.arange(len(test_a))
        col_b = {t: len(test_a) + np.arange(len(test_b)) * len(tasks) + j for j, t in enumerate(tasks)}
        print(f"{exp}: {len(subsets)} training sets, test (a) {len(test_a)}, test (b) {len(test_b)}, "
              f"matrix {X.shape}")

        P = np.full((2 * len(subsets), len(te_keys)), np.nan)
        row = 0
        for s_i, s in enumerate(subsets.itertuples()):
            people, use = s.participant_ids.split(";"), s.tasks.split(";")
            tr = [(i, t) for i in people for t in use]
            idx = [row_of[kk] for kk in tr]
            grp = np.array([i for i, _ in tr])
            minutes = float(sum(min_of[kk] for kk in tr))
            test_min = float(np.mean([sum(min_of[(i, t)] for t in use) for i in test_b]))
            for target in ("age", "sex"):
                yt = y_all[target]
                pred, alpha, _ = fit_predict(X[idx], yt.loc[grp].to_numpy(), grp, Xte, alphas, folds, fold_key[target](s))
                P[row] = pred
                ya, yb = yt.loc[test_a].to_numpy(), yt.loc[test_b].to_numpy()
                pa = pred[col_a]
                Pb = np.stack([pred[col_b[t]] for t in use], axis=1)
                rest_b, avg_b = pred[col_b["RestingState"]], Pb.mean(axis=1)
                fits.append({"experiment": exp, "row": row, "design": s.design, "target": target, "n": s.n,
                             "resample": s.resample, "k": s.k, "tasks": s.tasks, "n_rows": len(idx),
                             "train_minutes": minutes, "test_b_minutes_per_person": test_min, "alpha": alpha,
                             "alpha_at_lower_edge": bool(alpha <= alphas[0]),
                             "alpha_at_upper_edge": bool(alpha >= alphas[-1])})
                mrow = {"experiment": exp, "row": row, "design": s.design, "target": target, "n": s.n,
                        "resample": s.resample, "k": s.k, "alpha": alpha}
                if target == "age":
                    mrow.update(metric_a=mae(ya, pa), r2_a=r2(ya, pa), metric_b_rest_only=mae(yb, rest_b),
                                metric_b_averaged=mae(yb, avg_b))
                else:
                    mrow.update(metric_a=auc(ya, pa), metric_b_rest_only=auc(yb, rest_b), metric_b_averaged=auc(yb, avg_b))
                metrics.append(mrow)
                row += 1
            if s_i % 100 == 0:
                print(f"  {s_i + 1} of {len(subsets)} training sets")
        np.savez_compressed(out / f"predictions_{exp}.npz", P=P)
        del X, Xte, P

    fits, metrics = pd.DataFrame(fits), pd.DataFrame(metrics)
    fits.to_csv(out / "fits.tsv", sep="\t", index=False, lineterminator="\n")
    metrics.to_csv(out / "metrics.tsv", sep="\t", index=False, lineterminator="\n")

    # Reproduction check against the outputs of record
    def compare(exp, target, ref_file, mapping, ref_filter=None, design_col=False):
        if not ref_file.exists():
            return
        ref = pd.read_csv(ref_file, sep="\t")
        if ref_filter is not None:
            ref = ref_filter(ref)
        key = ["n", "resample", "k"] + (["design"] if design_col else [])
        ref = ref[key + list(mapping.values())].rename(columns={c: "ref__" + c for c in mapping.values()})
        mine = metrics[(metrics["experiment"] == exp) & (metrics["target"] == target)]
        j = mine.merge(ref, on=key)
        for mine_col, ref_col in mapping.items():
            d = np.abs(j[mine_col].to_numpy(float) - j["ref__" + ref_col].to_numpy(float))
            if mine_col == "alpha":
                d = np.abs(np.log10(j[mine_col].to_numpy(float)) - np.log10(j["ref__" + ref_col].to_numpy(float)))
            checks.append({"experiment": exp, "target": target, "quantity": mine_col,
                           "reference": f"{ref_file.parent.name}:{ref_col}", "n_compared": len(j),
                           "n_expected": len(mine), "max_abs_diff": float(np.nanmax(d)) if len(d) else np.nan})

    ind = lambda d: d[d["alignment"] == "indicator"]  # noqa: E731
    if "tier1" in args.experiments:
        compare("tier1", "age", root / "06_task_diversity_ridge" / "results.tsv",
                {"metric_a": "mae", "r2_a": "r2", "alpha": "alpha"}, ind)
        compare("tier1", "age", root / "07_task_diversity_measurement" / "results.tsv",
                {"metric_b_rest_only": "mae_rest_only", "metric_b_averaged": "mae_averaged"}, ind)
        compare("tier1", "sex", root / "11_sex_task_diversity" / "results.tsv",
                {"metric_a": "auc_a", "metric_b_rest_only": "auc_b_rest_only", "metric_b_averaged": "auc_b_averaged",
                 "alpha": "alpha"}, ind)
    if "tier2" in args.experiments:
        for target in ("age", "sex"):
            compare("tier2", target, root / "28_task_diversity_tier2" / "results.tsv",
                    {"metric_a": "metric_a", "metric_b_rest_only": "metric_b_rest_only",
                     "metric_b_averaged": "metric_b_averaged", "alpha": "alpha"},
                    lambda d, t=target: d[d["target"] == t], design_col=True)
    chk = pd.DataFrame(checks)
    chk.to_csv(out / "reproduction_check.tsv", sep="\t", index=False, lineterminator="\n")
    if len(chk):
        print(chk.to_string(index=False))

    # Where the regularization landed (D066): both edges of the grid, with the accuracy of each class
    thr, lo_edge = float(td["collapse_alpha"]), float(alphas[0])
    cls = lambda a: np.where(a <= lo_edge * 1.0001, "lower_edge", np.where(a >= thr, "collapse", "interior"))  # noqa: E731
    parts = [metrics.assign(source="30_" + metrics["experiment"], alpha_class=cls(metrics["alpha"].to_numpy()))]
    for name, f, col in (("04_age", root / "04_learning_curves_ridge" / "results.tsv", "mae"),
                         ("10_sex", root / "10_sex_learning_curves" / "results.tsv", "auc")):
        if f.exists():
            d = pd.read_csv(f, sep="\t")
            parts.append(d.assign(source=name, design="random", target=name[3:], k=1, metric_a=d[col],
                                  alpha_class=cls(d["alpha"].to_numpy())))
    allf = pd.concat(parts, ignore_index=True)
    edge_rows = []
    for (src_, target, design, n, k), g in allf.groupby(["source", "target", "design", "n", "k"]):
        row = {"source": src_, "target": target, "design": design, "n": n, "k": k, "n_fits": len(g)}
        for c in ("lower_edge", "interior", "collapse"):
            gc = g[g["alpha_class"] == c]
            row[f"share_{c}"] = len(gc) / len(g)
            row[f"metric_mean_{c}"] = float(gc["metric_a"].mean()) if len(gc) else np.nan
        edge_rows.append(row)
    pd.DataFrame(edge_rows).to_csv(out / "alpha_edges.tsv", sep="\t", index=False, lineterminator="\n")

    write_manifest(out, __file__, args.out_root, inputs=inputs,
                   extra={"experiments": args.experiments, "smoke": args.smoke, "n_fits": int(len(fits)),
                          "reproduction_max_abs_diff": float(chk["max_abs_diff"].max()) if len(chk) else None})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

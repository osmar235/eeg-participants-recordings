r"""23_deep_task_diversity.py

ShallowNet version of the task diversity experiment (decision D056). RUNS IN THE DEEP LEARNING
ENVIRONMENT:  .\.venv-dl\Scripts\python.exe scripts\23_deep_task_diversity.py

Training sets: exactly those of script 06 (people and tasks per (N, resample, K) from its
subsets.tsv), first config deep_tasks.n_resamples resamples. Each training set is the 4 s windows
(script 22) of its people's K recordings. Network and training: config deep (ShallowFBCSPNet,
D049), unchanged; a fixed number of epochs, so more recordings also mean more parameter updates.
The initial weights depend on the seed, N and resample but not on K, so the K arms of one training
set start from identical weights and differ only in their data.

Two evaluations per trained network, as in scripts 06, 07 and 11 (D029, D039):
  (a) every person of the fixed test set, resting state windows only (mean over windows)
  (b) test people with every Tier 1 task: prediction from resting state alone, and the mean of the
      per recording predictions over the K tasks of the training set (averaged protocol)
Age: L1 loss on standardized age; sex: binary cross entropy, label 1 = config
sex_target.positive_class; sex predictions are averaged as logits.

Resumable: each finished run is appended to results.tsv at once; runs already present are
skipped; the script refuses to resume across git commits. Runs are ordered resample by resample,
so an interrupted run leaves complete designs for the finished resamples.

Inputs : outputs/22_windows_tasks/ (manifest, recordings) and its cache;
         outputs/06_task_diversity_ridge/subsets.tsv; outputs/05_features_tasks_logpsd/task_pool.tsv
Outputs: outputs/23_deep_task_diversity/
  results.tsv   one row per (target, N, resample, K, seed)
  summary.tsv   per (target, N, K): means and SDs of (a), (b) rest only, (b) averaged; minutes
  deep_task_diversity.png/.pdf
  run_manifest.json (includes torch, CUDA and GPU details)

Variants (D070): --variant NAME applies config deep_task_variants.NAME and writes to
outputs/23_deep_task_diversity/NAME/. Without --variant the run of record above is unchanged.
  steps: match_k1     every K arm of a training set gets exactly the number of parameter updates
                      of its K = 1 arm (35 epochs over the resting state windows)
  windows: match_rest every training person contributes as many windows as their resting state
                      recording has, drawn as evenly as possible across their K recordings (at
                      random within a recording), so the data volume per person and the number of
                      updates match the K = 1 arm and only the variety of recordings changes
  data: rest_only     (with steps: match_k, D073) every training set of K > 1 is replaced by the
                      resting state windows of the same people, trained for exactly the number of
                      updates its K arm made in the run of record (35 epochs over the K recordings);
                      K = 1 sets are skipped (identical to the run of record). Rows keep the K of the
                      budget they match; their tasks column is RestingState
  save_predictions    every fit's prediction for every test recording is kept, in the layout of
                      script 30 (fits.tsv, keys_tier1.tsv, predictions_tier1.npz), for script 31.
                      Also a duration matched test protocol (D071): each question b test person
                      gives as many windows as their resting state recording has, drawn as evenly
                      as possible across the K recordings, and the prediction is the mean over those
                      windows (set bm in the keys; columns mae_b_matched, auc_b_matched). At K = 1 it
                      equals resting state alone, so the comparison with resting state isolates the
                      variety of recordings at equal test minutes.
Smoke tests only: --smoke (1 epoch, N 25 and 50, one resample).
Runtime estimate (RTX 5080): about 9 minutes per resample (both targets), so about 4.5 hours for 30.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.deep import fit, git_commit, predict  # noqa: E402
from physioml.metrics import auc, balanced_accuracy  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402

COLUMNS = ["target", "n", "resample", "k", "seed", "tasks", "n_train_windows", "train_minutes",
           "mae_a", "r2_a", "mae_b_rest_only", "mae_b_averaged", "r2_b_averaged",
           "auc_a", "bacc_a", "auc_b_rest_only", "auc_b_averaged", "bacc_b_averaged",
           "final_loss", "seconds", "git_commit"]


def age_metrics(y, p):
    return float(np.mean(np.abs(p - y))), float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", default=None, help="name of an entry in config deep_task_variants (D070)")
    args = ap.parse_args()

    cfg = load_config()
    dp, dt, td, st = dict(cfg["deep"]), dict(cfg["deep_tasks"]), cfg["task_diversity"], cfg["sex_target"]
    var = dict(cfg["deep_task_variants"][args.variant]) if args.variant else {}
    dt.update({k: v for k, v in var.items() if k in ("n_resamples", "seeds", "targets")})
    match_steps, match_windows = var.get("steps") == "match_k1", var.get("windows") == "match_rest"
    rest_only, budget_k = var.get("data") == "rest_only", var.get("steps") == "match_k"
    if rest_only != budget_k:
        raise RuntimeError("data: rest_only and steps: match_k go together (D073).")
    save_pred = bool(var.get("save_predictions", False))
    epochs, n_res, seeds = int(dp["epochs"]), int(dt["n_resamples"]), list(dt["seeds"])
    if args.smoke:
        epochs, n_res = 1, 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    out = output_dir(__file__, args.out_root)
    if args.variant:
        out = out / args.variant
        out.mkdir(parents=True, exist_ok=True)
    root = REPO_ROOT / args.in_root

    m22 = json.loads((root / "22_windows_tasks" / "run_manifest.json").read_text(encoding="utf-8"))
    cache = REPO_ROOT / m22["cache_file_repo"] if "cache_file_repo" in m22 else data_root() / m22["cache_file"]
    if sha256_file(cache) != m22["cache_sha256"]:
        raise RuntimeError("Window cache does not match the hash recorded by script 22; rerun 22.")
    shape = tuple(m22["cache_shape"])
    mm = np.memmap(cache, mode="r", dtype=np.float16, shape=shape)
    recs = pd.read_csv(root / "22_windows_tasks" / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    rows_of = {(r.participant_id, r.task): np.arange(r.first_row, r.first_row + r.n_windows) for r in recs.itertuples()}
    minutes_of = {(r.participant_id, r.task): r.seconds / 60 for r in recs.itertuples()}
    tab = pd.read_csv(root / "05_features_tasks_logpsd" / "task_pool.tsv", sep="\t",
                      dtype={"participant_id": str}).set_index("participant_id")
    tasks = td["tiers"][td["tier"]]
    subsets = pd.read_csv(root / "06_task_diversity_ridge" / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    subsets = subsets[subsets["resample"] < n_res]
    if args.smoke:
        subsets = subsets[subsets["n"].isin([25, 50])]

    in_test = tab["in_test_set"].astype(str) == "True"
    test_a = sorted(i for i in tab.index[in_test] if (i, "RestingState") in rows_of)
    test_b = sorted(i for i in tab.index[in_test] if all((i, t) in rows_of for t in tasks))
    te_keys = [(i, "RestingState") for i in test_a] + [(i, t) for i in test_b for t in tasks if t != "RestingState"]

    def gather(keys, take=None):
        """Windows of the recordings `keys` (all, or the rows take[j] of recording j); owner = key index."""
        parts = [rows_of[kk] if take is None else take[j] for j, kk in enumerate(keys)]
        rows = np.concatenate(parts)
        owner = np.concatenate([[j] * len(pp) for j, pp in enumerate(parts)])
        order = np.argsort(rows)
        return torch.from_numpy(np.asarray(mm[rows[order]])).to(dev), owner[order]

    def balanced_take(ids, use, rng, src=None):
        """D070 windows match_rest: per person as many windows as their resting state recording,
        split as evenly as possible across the K recordings (a short recording gives all it has and
        the rest is shared by the others), drawn at random within each recording. src maps
        (person, task) to the candidate rows (default: the cache rows of the recording)."""
        src = rows_of if src is None else src
        take = []
        for i in ids:
            sizes = np.array([len(src[(i, t)]) for t in use])
            total, quota = int(sizes[use.index("RestingState")]), np.zeros(len(use), int)
            left = total
            while left > 0:
                open_ = np.where(quota < sizes)[0]
                share = np.full(len(open_), left // len(open_))
                share[rng.permutation(len(open_))[:left % len(open_)]] += 1
                add = np.minimum(share, sizes[open_] - quota[open_])
                quota[open_] += add
                left = total - int(quota.sum())
            for t, q in zip(use, quota):
                rr = src[(i, t)]
                take.append(np.sort(rng.choice(rr, size=q, replace=False)) if q < len(rr) else rr)
        return take

    Xte, rec_te = gather(te_keys)           # rec_te: index into te_keys for every test window
    key_pos = {kk: j for j, kk in enumerate(te_keys)}
    pos_rec = pd.Series(np.arange(len(rec_te))).groupby(rec_te).apply(np.asarray)
    win_of = {kk: pos_rec[key_pos[kk]] for kk in te_keys}                # test window positions per recording
    win_of.update({(i, "RestingState"): pos_rec[key_pos[(i, "RestingState")]] for i in test_b})
    commit = git_commit()
    columns = COLUMNS + (["n_steps"] if args.variant else []) + (["mae_b_matched", "auc_b_matched"] if save_pred else [])
    pred_dir = out / "predictions"
    if save_pred:
        pred_dir.mkdir(exist_ok=True)
    res_file = out / "results.tsv"
    done = pd.read_csv(res_file, sep="\t") if res_file.exists() else pd.DataFrame()
    if len(done) and set(done["git_commit"].dropna()) - {commit}:
        raise RuntimeError("results.tsv contains runs from another commit; delete it or return to that commit.")
    done_keys = set(zip(done.get("target", []), done.get("n", []), done.get("resample", []),
                        done.get("k", []), done.get("seed", [])))
    labels = {"age": tab["age"].astype(float),
              "sex": (tab["sex"].astype(str) == st["positive_class"]).astype(float)}
    print(f"Test (a) {len(test_a)} people, test (b) {len(test_b)} people, {len(subsets)} training sets, device {dev}")

    for r in sorted(subsets["resample"].unique()):
        for s in subsets[subsets["resample"] == r].sort_values(["n", "k"]).itertuples():
            todo = [(t, sd_) for t in dt["targets"] for sd_ in seeds if (t, s.n, s.resample, s.k, sd_) not in done_keys]
            if not todo or (rest_only and s.k == 1):
                continue
            ids, use = s.participant_ids.split(";"), s.tasks.split(";")
            n_budget = sum(len(rows_of[(i, t)]) for i in ids for t in use)   # windows of the K arm of record
            if rest_only:
                use = ["RestingState"]
            keys = [(i, t) for i in ids for t in use]
            take = balanced_take(ids, use, np.random.default_rng([s.n, s.resample, s.k, 2370])) if match_windows else None
            Xtr, own_tr = gather(keys, take)
            person_tr = np.array([keys[j][0] for j in own_tr])
            minutes = float(sum(minutes_of[kk] for kk in keys))
            if match_windows:   # minutes actually used: windows times window length
                minutes = float(len(own_tr) * float(cfg["deep"]["window_s"]) / 60)
            n_rest = sum(len(rows_of[(i, "RestingState")]) for i in ids)
            max_steps = epochs * int(np.ceil(n_rest / int(dp["batch_size"]))) if match_steps else None
            if budget_k:
                max_steps = epochs * int(np.ceil(n_budget / int(dp["batch_size"])))
            for target, seed in todo:
                t0 = time.time()
                y_all = labels[target]
                mu, sd = (float(y_all.loc[ids].mean()), float(y_all.loc[ids].std(ddof=0)) or 1.0) \
                    if target == "age" else (0.0, 1.0)
                ytr = torch.tensor((y_all.loc[person_tr].to_numpy() - mu) / sd, dtype=torch.float32, device=dev)
                model, final_loss = fit(dp, Xtr, torch.arange(len(ytr), device=dev), ytr, float(dp["lr"]), epochs,
                                        seed * 100003 + s.n * 101 + s.resample, [seed, s.n, s.resample, s.k, 23],
                                        shape[1], shape[2], dev, target, max_steps=max_steps)
                pw = predict(model, Xte, dev, 1024)
                rec_pred = pd.Series(pw).groupby(rec_te).mean() * sd + mu      # one value per test recording
                p_a = rec_pred.loc[[key_pos[(i, "RestingState")] for i in test_a]].to_numpy()
                P_b = np.stack([rec_pred.loc[[key_pos[(i, t)] for i in test_b]].to_numpy() for t in use], axis=1)
                p_b_rest, p_b_avg = P_b[:, use.index("RestingState")], P_b.mean(axis=1)
                if save_pred:   # D071: duration matched test protocol, same windows for both targets
                    tk = balanced_take(test_b, use, np.random.default_rng([s.n, s.resample, s.k, 2380]), win_of)
                    p_b_m = np.array([pw[np.concatenate(tk[j * len(use):(j + 1) * len(use)])].mean()
                                      for j in range(len(test_b))]) * sd + mu
                ya, yb = y_all.loc[test_a].to_numpy(), y_all.loc[test_b].to_numpy()
                row = {"target": target, "n": s.n, "resample": s.resample, "k": s.k, "seed": seed, "tasks": ";".join(use),
                       "n_train_windows": int(len(ytr)), "train_minutes": minutes, "final_loss": final_loss,
                       "seconds": round(time.time() - t0, 1), "git_commit": commit,
                       "n_steps": max_steps if max_steps is not None else epochs * int(np.ceil(len(ytr) / int(dp["batch_size"])))}
                if save_pred:
                    np.save(pred_dir / f"{target}_{s.n}_{s.resample}_{s.k}_{seed}.npy",
                            np.concatenate([rec_pred.sort_index().to_numpy(), p_b_m]))
                if target == "age":
                    row["mae_a"], row["r2_a"] = age_metrics(ya, p_a)
                    row["mae_b_rest_only"] = age_metrics(yb, p_b_rest)[0]
                    row["mae_b_averaged"], row["r2_b_averaged"] = age_metrics(yb, p_b_avg)
                    if save_pred:
                        row["mae_b_matched"] = age_metrics(yb, p_b_m)[0]
                else:
                    prev = float(y_all.loc[ids].mean())
                    row["auc_a"] = auc(ya, p_a)
                    row["bacc_a"] = balanced_accuracy(ya, 1 / (1 + np.exp(-p_a)), prev)
                    row["auc_b_rest_only"] = auc(yb, p_b_rest)
                    row["auc_b_averaged"] = auc(yb, p_b_avg)
                    if save_pred:
                        row["auc_b_matched"] = auc(yb, p_b_m)
                    row["bacc_b_averaged"] = balanced_accuracy(yb, 1 / (1 + np.exp(-p_b_avg)), prev)
                pd.DataFrame([row]).reindex(columns=columns).to_csv(res_file, sep="\t", index=False, lineterminator="\n",
                                                                   mode="a", header=not res_file.exists())
                val = row.get("mae_a", row.get("auc_a"))
                print(f"  r={s.resample} N={s.n} K={s.k} {target} seed={seed}: {val:.3f} ({row['seconds']} s)")
                del model
            del Xtr
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    res = pd.read_csv(res_file, sep="\t")
    if save_pred:
        # Layout of script 30: set a = resting state of test_a; set b = every tier task of test_b
        lay = ([("a", i, "RestingState") for i in test_a] + [("b", i, t) for i in test_b for t in tasks]
               + [("bm", i, "matched") for i in test_b])
        cols = np.array([key_pos[(i, t)] for _, i, t in lay[:len(lay) - len(test_b)]]
                        + list(len(te_keys) + np.arange(len(test_b))))
        keys_df = pd.DataFrame(lay, columns=["set", "participant_id", "task"])
        keys_df["age"] = labels["age"].loc[keys_df["participant_id"]].to_numpy()
        keys_df["sex01"] = labels["sex"].loc[keys_df["participant_id"]].to_numpy()
        keys_df["release"] = tab["release"].loc[keys_df["participant_id"]].to_numpy()
        keys_df.insert(0, "col", np.arange(len(keys_df)))
        keys_df.to_csv(out / "keys_tier1.tsv", sep="\t", index=False, lineterminator="\n")
        fits_df = res.sort_values(["target", "n", "resample", "k", "seed"]).reset_index(drop=True)
        P = np.stack([np.load(pred_dir / f"{r.target}_{r.n}_{r.resample}_{r.k}_{r.seed}.npy")[cols]
                      for r in fits_df.itertuples()])
        np.savez_compressed(out / "predictions_tier1.npz", P=P)
        fits_df.assign(experiment="tier1", design="random", row=np.arange(len(fits_df))).to_csv(
            out / "fits.tsv", sep="\t", index=False, lineterminator="\n")
    rows = []
    for (target, n, k), g in res.groupby(["target", "n", "k"]):
        m = ("mae_a", "mae_b_rest_only", "mae_b_averaged") if target == "age" else ("auc_a", "auc_b_rest_only", "auc_b_averaged")
        g = g.groupby("resample")[list(m) + ["train_minutes"]].mean()      # seeds averaged within a training set
        rows.append({"target": target, "n": n, "k": k, "metric": m[0][:3], "n_resamples": len(g),
                     "a_mean": g[m[0]].mean(), "a_sd": g[m[0]].std(ddof=1),
                     "b_rest_only_mean": g[m[1]].mean(), "b_averaged_mean": g[m[2]].mean(),
                     "b_averaged_sd": g[m[2]].std(ddof=1), "train_minutes_mean": g["train_minutes"].mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False, lineterminator="\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for row_i, (target, lab) in enumerate([("age", "Test MAE (years)"), ("sex", "Test AUC (sex)")]):
        for k, s_ in summ[summ["target"] == target].groupby("k"):
            name = "rest only" if k == 1 else f"rest + {k - 1}"
            ax[row_i, 0].plot(s_["n"], s_["a_mean"], "o-", label=name)
            ax[row_i, 1].plot(s_["n"], s_["b_averaged_mean"], "o-", label=name)
        for col_i, ttl in enumerate(["(a) test people give resting state", "(b) test people give the same K tasks"]):
            axi = ax[row_i, col_i]
            axi.set_xscale("log"); axi.set_xlabel("Training people (N)"); axi.set_ylabel(lab)
            axi.set_title(f"ShallowNet{', ' + args.variant if args.variant else ''}, {ttl}", fontsize=9); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"deep_task_diversity.{ext}", dpi=200)

    import braindecode
    write_manifest(out, __file__, args.out_root,
                   inputs={"cache_sha256": m22["cache_sha256"],
                           "subsets06_sha256": sha256_file(root / "06_task_diversity_ridge" / "subsets.tsv"),
                           "task_pool05_sha256": sha256_file(root / "05_features_tasks_logpsd" / "task_pool.tsv"),
                           "recordings22_sha256": sha256_file(root / "22_windows_tasks" / "recordings.tsv")},
                   extra={"torch": torch.__version__, "cuda": torch.version.cuda, "braindecode": braindecode.__version__,
                          "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
                          "architecture": dp["architecture"], "lr": dp["lr"], "epochs": epochs,
                          "n_resamples": n_res, "seeds": seeds, "smoke": args.smoke, "variant": args.variant,
                          "variant_settings": var,
                          "n_test_a": len(test_a), "n_test_b": len(test_b)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

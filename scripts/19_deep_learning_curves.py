r"""19_deep_learning_curves.py

Deep network learning curves (decisions D024, D047 to D049). RUNS IN THE DEEP LEARNING ENVIRONMENT:
  .\.venv-dl\Scripts\python.exe scripts\19_deep_learning_curves.py

Model: braindecode ShallowFBCSPNet on the 4 s, 19 channel resting state windows of script 18.
Training people: the first config deep.n_resamples resamples of every N of script 04 (identical
people to the ridge models); each subset is trained from config deep.seeds random starts, which
separates participant sampling from initialization variance. Test: the fixed 600 person test set of
script 04. A person's prediction is the mean over their windows.
Age: L1 loss on age standardized with the training people's mean and SD. Sex: binary cross entropy
on the label (1 = config sex_target.positive_class).

Resumable: each finished run is appended to results.tsv at once, and runs already present are
skipped when the script is started again (useful for long runs; every row records its git commit,
and the script refuses to resume across different commits).

Inputs : outputs/18_windows_rest/ (index, manifest) and its cache; outputs/04_learning_curves_ridge/;
         outputs/03_features_rest_logpsd/participants_features.tsv (age, sex)
Outputs: outputs/19_deep_learning_curves/
  results.tsv   one row per (target, N, resample, seed): MAE or AUC and balanced accuracy, time
  summary.tsv   per (target, N): mean, SD, percentiles, and the split of variance into participant
                sampling and random start components
  deep_learning_curve.png/.pdf
  run_manifest.json (includes torch, CUDA and GPU details)
Variants (D051): --variant NAME applies the overrides in config deep_variants.NAME to the deep
section and writes to outputs/19_deep_learning_curves/NAME/ instead; without --variant the base
settings and the base folder are used (the first run of record, ShallowNet with 10 resamples).
Architectures: "shallow" (ShallowFBCSPNet) and "deep4" (Deep4Net, pooling set in config deep.deep4).
Learning rate selection (D053): when the variant sets lr_grid, each run first splits its own training
people into a tuning part and a validation part (config val_fraction of the people, about 20 percent,
stratified on the target, the same split for every seed), trains one network per learning rate in
lr_grid on the tuning part, scores it on the validation people (person predictions: L1 in years for
age, binary cross entropy for sex), and then retrains on all training people with the best learning
rate. The test set is never used for the choice. results.tsv records the chosen learning rate and the
validation losses; lr_selection.tsv counts the choices per (target, N).
Smoke tests only: --smoke (1 epoch, N 20 and 50, one resample, one seed).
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
from physioml.deep import fit, git_commit, person_loss, predict, validation_split  # noqa: E402
from physioml.metrics import auc, balanced_accuracy  # noqa: E402
from physioml.provenance import REPO_ROOT, data_root, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


COLUMNS = ["target", "n", "resample", "seed", "mae", "r2", "auc", "balanced_accuracy",
           "n_train_windows", "final_loss", "lr", "n_val_people", "val_losses", "seconds", "git_commit"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", default=None, help="name of an entry in config deep_variants (D051)")
    args = ap.parse_args()

    cfg = load_config()
    dp, st = dict(cfg["deep"]), cfg["sex_target"]
    if args.variant:
        dp.update(cfg["deep_variants"][args.variant])
    epochs, n_res, seeds = int(dp["epochs"]), int(dp["n_resamples"]), list(dp["seeds"])
    lr_grid = [float(v) for v in dp["lr_grid"]] if dp.get("lr_grid") else None
    if args.smoke:
        epochs, n_res, seeds = 1, 1, seeds[:1]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    out = output_dir(__file__, args.out_root)
    if args.variant:
        out = out / args.variant
        out.mkdir(parents=True, exist_ok=True)
    root = REPO_ROOT / args.in_root
    m18 = json.loads((root / "18_windows_rest" / "run_manifest.json").read_text(encoding="utf-8"))
    cache = data_root() / m18["cache_file"]
    if sha256_file(cache) != m18["cache_sha256"]:
        raise RuntimeError("Window cache does not match the hash recorded by script 18; rerun 18.")
    shape = tuple(m18["cache_shape"])
    mm = np.memmap(cache, mode="r", dtype=np.float16, shape=shape)
    widx = pd.read_csv(root / "18_windows_rest" / "windows_index.tsv", sep="\t", dtype={"participant_id": str})
    rows_of = widx.groupby("participant_id")["row"].apply(np.array).to_dict()
    meta = pd.read_csv(root / "03_features_rest_logpsd" / "participants_features.tsv", sep="\t",
                       dtype={"participant_id": str}).set_index("participant_id")
    test_ids = [i for i in pd.read_csv(root / "04_learning_curves_ridge" / "test_set.tsv", sep="\t",
                                       dtype={"participant_id": str})["participant_id"] if i in rows_of]
    subsets = pd.read_csv(root / "04_learning_curves_ridge" / "subsets.tsv", sep="\t", dtype={"participant_ids": str})
    subsets = subsets[subsets["resample"] < n_res]
    if args.smoke:
        subsets = subsets[subsets["n"].isin([20, 50])]

    def gather(ids):
        rows = np.concatenate([rows_of[i] for i in ids])
        owner = np.concatenate([[i] * len(rows_of[i]) for i in ids])
        order = np.argsort(rows)
        return torch.from_numpy(np.asarray(mm[rows[order]])).to(dev), owner[order]

    Xte, own_te = gather(test_ids)
    own_codes = pd.Series(own_te).astype("category")
    commit = git_commit()
    res_file = out / "results.tsv"
    done = pd.read_csv(res_file, sep="\t") if res_file.exists() else pd.DataFrame()
    if len(done) and set(done["git_commit"].dropna()) - {commit}:
        raise RuntimeError("results.tsv contains runs from another commit; delete it or return to that commit.")
    done_keys = set(zip(done.get("target", []), done.get("n", []), done.get("resample", []), done.get("seed", [])))

    for target in dp["targets"]:
        y_all = meta["age"].astype(float) if target == "age" else (meta["sex"].astype(str) == st["positive_class"]).astype(float)
        y_te_people = y_all.loc[list(own_codes.cat.categories)].to_numpy()
        for s in subsets.itertuples():
            for seed in seeds:
                if (target, s.n, s.resample, seed) in done_keys:
                    continue
                t0 = time.time()
                ids = s.participant_ids.split(";")
                Xtr, own_tr = gather(ids)
                y_people = y_all.loc[ids]
                tseed, gseed = seed * 100003 + s.n * 101 + s.resample, [seed, s.n, s.resample, 19]
                row = {"target": target, "n": s.n, "resample": s.resample, "seed": seed, "git_commit": commit}
                lr = float(dp["lr"]) if lr_grid is None else None
                if lr_grid is not None:
                    # D053: learning rate chosen on validation people taken from this training set only
                    tune_ids, val_ids = validation_split(ids, y_people.to_numpy(), float(dp["val_fraction"]),
                                                         np.random.default_rng([s.n, s.resample, 19, 2]))
                    val_set = set(val_ids)
                    is_val = np.array([o in val_set for o in own_tr])
                    tune_idx = torch.from_numpy(np.flatnonzero(~is_val)).to(dev)
                    val_idx = torch.from_numpy(np.flatnonzero(is_val)).to(dev)
                    yt = y_all.loc[tune_ids]
                    tmu, tsd = (float(yt.mean()), float(yt.std(ddof=0)) or 1.0) if target == "age" else (0.0, 1.0)
                    ytune = torch.tensor((y_all.loc[own_tr[~is_val]].to_numpy() - tmu) / tsd, dtype=torch.float32, device=dev)
                    losses = []
                    for cand in lr_grid:
                        m_, _ = fit(dp, Xtr, tune_idx, ytune, cand, epochs, tseed, gseed, shape[1], shape[2], dev, target)
                        pv = predict(m_, Xtr, dev, 1024, idx=val_idx)
                        losses.append(person_loss(pv, own_tr[is_val], y_all, target, tmu, tsd))
                        del m_
                    lr = float(lr_grid[int(np.argmin(losses))])
                    row.update(n_val_people=len(val_ids), val_losses=";".join(f"{v:.6g}" for v in losses))
                mu, sd = (float(y_people.mean()), float(y_people.std(ddof=0)) or 1.0) if target == "age" else (0.0, 1.0)
                ytr = torch.tensor(((y_all.loc[own_tr].to_numpy() - mu) / sd), dtype=torch.float32, device=dev)
                all_idx = torch.arange(len(ytr), device=dev)
                model, final_loss = fit(dp, Xtr, all_idx, ytr, lr, epochs, tseed, gseed, shape[1], shape[2], dev, target)
                pw = predict(model, Xte, dev, 1024)
                person = pd.Series(pw).groupby(own_codes.cat.codes.to_numpy()).mean().to_numpy() * sd + mu
                row.update(n_train_windows=int(len(ytr)), final_loss=final_loss, lr=lr,
                           seconds=round(time.time() - t0, 1))
                if target == "age":
                    row["mae"] = float(np.mean(np.abs(person - y_te_people)))
                    row["r2"] = float(1 - np.sum((person - y_te_people) ** 2) / np.sum((y_te_people - y_te_people.mean()) ** 2))
                else:
                    prev = float(y_people.mean())
                    prob = 1 / (1 + np.exp(-person))
                    row["auc"] = auc(y_te_people, person)
                    row["balanced_accuracy"] = balanced_accuracy(y_te_people, prob, prev)
                pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(res_file, sep="\t", index=False, lineterminator="\n",
                                           mode="a", header=not res_file.exists())
                print(f"  {target} N={s.n} r={s.resample} seed={seed}: "
                      f"{row.get('mae', row.get('auc')):.3f}, lr {lr:g} ({row['seconds']} s)")
                del Xtr, model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    res = pd.read_csv(res_file, sep="\t")
    rows = []
    for (target, n), g in res.groupby(["target", "n"]):
        col = "mae" if target == "age" else "auc"
        by_sub = g.groupby("resample")[col]
        within = float(by_sub.var(ddof=1).mean()) if g["seed"].nunique() > 1 else float("nan")
        between = float(by_sub.mean().var(ddof=1)) if g["resample"].nunique() > 1 else float("nan")
        k = g["seed"].nunique()
        rows.append({"target": target, "n": n, "metric": col, "mean": g[col].mean(), "sd": g[col].std(ddof=1),
                     "p2_5": g[col].quantile(.025), "p97_5": g[col].quantile(.975),
                     "var_random_start": within,
                     "var_participant_sampling": between - within / k if np.isfinite(within) else between,
                     "n_runs": len(g), "median_seconds": g["seconds"].median()})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.tsv", sep="\t", index=False, lineterminator="\n")
    if lr_grid is not None:
        sel = res.groupby(["target", "n"])["lr"].value_counts().rename("n_runs").reset_index()
        sel.sort_values(["target", "n", "lr"]).to_csv(out / "lr_selection.tsv", sep="\t", index=False, lineterminator="\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, (target, col, lab) in zip(ax, [("age", "mae", "Test MAE (years)"), ("sex", "auc", "Test AUC (sex)")]):
        d, s_ = res[res["target"] == target], summ[summ["target"] == target]
        if d.empty:
            continue
        axi.scatter(d["n"], d[col], s=8, alpha=.35, color="grey", label="individual runs")
        axi.plot(s_["n"], s_["mean"], "o-", color="black", label=f"mean ({dp['architecture']})")
        grid = sorted(d["n"].unique())
        axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
        axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"deep_learning_curve.{ext}", dpi=200)

    import braindecode
    write_manifest(out, __file__, args.out_root,
                   inputs={"cache_sha256": m18["cache_sha256"],
                           "subsets04_sha256": sha256_file(root / "04_learning_curves_ridge" / "subsets.tsv"),
                           "test_set_sha256": sha256_file(root / "04_learning_curves_ridge" / "test_set.tsv")},
                   extra={"torch": torch.__version__, "cuda": torch.version.cuda, "braindecode": braindecode.__version__,
                          "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
                          "variant": args.variant, "architecture": dp["architecture"], "lr": dp["lr"],
                          "lr_grid": lr_grid, "val_fraction": dp.get("val_fraction") if lr_grid else None,
                          "weight_decay": dp["weight_decay"],
                          "epochs": epochs, "n_resamples": n_res, "seeds": seeds, "smoke": args.smoke,
                          "n_test": len(test_ids)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

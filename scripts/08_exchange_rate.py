r"""08_exchange_rate.py

Summary statistics of record for the task diversity results (decisions D037, D038). No model
fitting; reads the per resample results of scripts 04, 06 and 07.

1. people_equivalent.tsv: for every (alignment, N, K) of script 06, the number of rest only
   training people that gives the same mean test MAE, by interpolating the rest only curve
   (K = 1) in log N, with a 95 percent bootstrap interval over resamples. Values outside the rest
   only grid are reported as censored (below the smallest or above the largest N).
2. minutes_to_target.tsv: for every (alignment, K), the training EEG minutes needed to reach each
   target MAE, by interpolating in log minutes, and the ratio to rest only.
3. paired_differences.tsv: mean paired difference in test MAE between K tasks and rest only on
   identical people (script 06), with SE and the share of resamples where tasks helped.
4. collapse_rates.tsv: share of fits whose chosen ridge strength is at or above the collapse
   threshold (D037), for scripts 04, 06 and 07.
5. age_distribution.tsv: age description of the participants with resting state features
   (script 05), overall and for the test set, and counts per year of age.
6. protocol_comparison.tsv: question (b) as a whole protocol (D039). For identical training people,
   the model trained with K tasks and scored on the average over each test person's K recordings,
   against the rest only protocol (K = 1, resting state only), from script 07. Positive gain means
   the K task protocol is better; with SE and the share of resamples where it is better.

Inputs : outputs/04_learning_curves_ridge/results.tsv, outputs/05_features_tasks_logpsd/task_pool.tsv,
         outputs/06_task_diversity_ridge/results.tsv, outputs/07_task_diversity_measurement/results.tsv
Outputs: outputs/08_exchange_rate/ (the files above, people_equivalent.png/.pdf, run_manifest.json)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\08_exchange_rate.py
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def interp_x_for_y(y_target, xs, ys):
    """x where the decreasing curve ys(xs) reaches y_target, interpolated in log x; censored flags."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if y_target > ys[0]:
        return xs[0], "below_grid"
    if y_target < ys[-1]:
        return xs[-1], "above_grid"
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 - y_target) * (y1 - y_target) <= 0 and y0 != y1:
            f = (y0 - y_target) / (y0 - y1)
            return float(np.exp(np.log(xs[i]) + f * (np.log(xs[i + 1]) - np.log(xs[i])))), "interpolated"
    return float("nan"), "not_monotone"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    td = cfg["task_diversity"]
    seed, n_boot = int(cfg["seed"]), int(td["bootstrap"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    f04 = root / "04_learning_curves_ridge" / "results.tsv"
    f05 = root / "05_features_tasks_logpsd" / "task_pool.tsv"
    f06 = root / "06_task_diversity_ridge" / "results.tsv"
    f07 = root / "07_task_diversity_measurement" / "results.tsv"
    r04, r06, r07 = (pd.read_csv(f, sep="\t") for f in (f04, f06, f07))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8]))

    # 1. People equivalents
    rows = []
    for align, d in r06.groupby("alignment"):
        base = d[d["k"] == 1].pivot(index="resample", columns="n", values="mae")
        ns = base.columns.to_numpy()
        for (n, k), cell in d.groupby(["n", "k"]):
            v = cell.set_index("resample")["mae"]
            est, flag = interp_x_for_y(v.mean(), ns, base.mean().to_numpy())
            boots = []
            for _ in range(n_boot):
                bi = rng.integers(0, len(base), len(base))
                vi = rng.integers(0, len(v), len(v))
                x, f = interp_x_for_y(v.to_numpy()[vi].mean(), ns, base.to_numpy()[bi].mean(axis=0))
                boots.append(x)
            lo, hi = np.nanquantile(boots, [.025, .975])
            rows.append({"alignment": align, "n": n, "k": k, "mae_mean": v.mean(),
                         "people_equivalent": est, "ci_low": lo, "ci_high": hi, "flag": flag,
                         "people_equivalent_per_person": est / n})
    peq = pd.DataFrame(rows)
    peq.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")

    # 2. Minutes to reach target accuracy
    rows = []
    for (align, k), d in r06.groupby(["alignment", "k"]):
        s = d.groupby("n").agg(m=("mae", "mean"), minutes=("train_minutes", "mean"))
        for target in td["mae_targets"]:
            mins, flag = interp_x_for_y(target, s["minutes"].to_numpy(), s["m"].to_numpy())
            if flag != "interpolated":
                mins = float("nan")   # target outside the range reached by this curve
            rows.append({"alignment": align, "k": k, "target_mae": target, "minutes": mins, "flag": flag})
    mt = pd.DataFrame(rows)
    ref = mt[mt["k"] == 1].set_index(["alignment", "target_mae"])["minutes"]
    mt["ratio_to_rest_only"] = mt.apply(lambda r: r["minutes"] / ref.loc[(r["alignment"], r["target_mae"])], axis=1)
    mt.to_csv(out / "minutes_to_target.tsv", sep="\t", index=False, lineterminator="\n")

    # 3. Paired differences (identical people across K)
    b = r06[r06["k"] == 1].set_index(["alignment", "n", "resample"])["mae"]
    rows = []
    for (align, n, k), g in r06[r06["k"] > 1].groupby(["alignment", "n", "k"]):
        d = g.set_index(["alignment", "n", "resample"])["mae"] - b.loc[g.set_index(["alignment", "n", "resample"]).index].to_numpy()
        rows.append({"alignment": align, "n": n, "k": k, "mean_diff_mae": d.mean(),
                     "se": d.std(ddof=1) / np.sqrt(len(d)), "p2_5": d.quantile(.025), "p97_5": d.quantile(.975),
                     "share_tasks_better": float((d < 0).mean()), "n_resamples": len(d)})
    pd.DataFrame(rows).to_csv(out / "paired_differences.tsv", sep="\t", index=False, lineterminator="\n")

    # 4. Collapse rates (D037)
    thr = float(td["collapse_alpha"])
    c04 = r04.assign(script="04", alignment="none", k=1).groupby(["script", "alignment", "n", "k"])["alpha"] \
        .apply(lambda a: float((a >= thr).mean()))
    c06 = r06.assign(script="06").groupby(["script", "alignment", "n", "k"])["alpha"].apply(lambda a: float((a >= thr).mean()))
    c07 = r07.assign(script="07").groupby(["script", "alignment", "n", "k"])["alpha"].apply(lambda a: float((a >= thr).mean()))
    pd.concat([c04, c06, c07]).rename("share_collapse").to_csv(out / "collapse_rates.tsv", sep="\t", lineterminator="\n")

    # 5. Age distribution of record
    pool = pd.read_csv(f05, sep="\t")
    pool = pool[pool["tasks_included"].fillna("").str.contains("RestingState")]
    pool["age"] = pd.to_numeric(pool["age"], errors="coerce")
    desc = []
    for name, d in [("all_with_rest", pool), ("test_set", pool[pool["in_test_set"].astype(str) == "True"])]:
        q = d["age"].quantile([0, .25, .5, .75, 1]).to_numpy()
        desc.append({"group": name, "n": len(d), "mean": d["age"].mean(), "sd": d["age"].std(),
                     "min": q[0], "q25": q[1], "median": q[2], "q75": q[3], "max": q[4],
                     "n_female": int((d["sex"] == "F").sum()), "n_male": int((d["sex"] == "M").sum())})
    counts = np.floor(pool["age"]).astype(int).value_counts().sort_index()
    pd.DataFrame(desc).to_csv(out / "age_distribution.tsv", sep="\t", index=False, lineterminator="\n")
    counts.rename_axis("age_year").rename("n_participants").to_csv(
        out / "age_counts_by_year.tsv", sep="\t", lineterminator="\n")

    # 6. Whole protocol comparison for question (b) (D039)
    b7 = r07[r07["k"] == 1].set_index(["alignment", "n", "resample"])["mae_rest_only"]
    rows = []
    for (align, n, k), g in r07[r07["k"] > 1].groupby(["alignment", "n", "k"]):
        gi = g.set_index(["alignment", "n", "resample"])
        d = b7.loc[gi.index].to_numpy() - gi["mae_averaged"].to_numpy()
        rows.append({"alignment": align, "n": n, "k": k, "gain_vs_rest_protocol": float(d.mean()),
                     "se": float(d.std(ddof=1) / np.sqrt(len(d))), "p2_5": float(np.quantile(d, .025)),
                     "p97_5": float(np.quantile(d, .975)), "share_better": float((d > 0).mean()),
                     "n_resamples": len(d)})
    pd.DataFrame(rows).to_csv(out / "protocol_comparison.tsv", sep="\t", index=False, lineterminator="\n")

    # Figure: people equivalents per enrolled person
    al = sorted(peq["alignment"].unique())
    fig, ax = plt.subplots(1, len(al), figsize=(5 * len(al), 4), squeeze=False)
    for j, a_name in enumerate(al):
        for k in sorted(peq["k"].unique()):
            s = peq[(peq["alignment"] == a_name) & (peq["k"] == k)]
            ax[0, j].errorbar(s["n"], s["people_equivalent"],
                              yerr=[np.clip(s["people_equivalent"] - s["ci_low"], 0, None),
                                    np.clip(s["ci_high"] - s["people_equivalent"], 0, None)],
                              fmt="o-", capsize=3, label="rest only" if k == 1 else f"rest + {k - 1}")
        lim = [peq["n"].min() * .8, peq["n"].max() * 1.25]
        ax[0, j].plot(lim, lim, ls=":", color="grey")
        ax[0, j].set_xscale("log"); ax[0, j].set_yscale("log")
        ax[0, j].set_xlabel("Training people (N), with K tasks each")
        ax[0, j].set_ylabel("Equivalent rest only people")
        ax[0, j].set_title(f"alignment: {a_name}", fontsize=9); ax[0, j].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"people_equivalent.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"results04_sha256": sha256_file(f04), "task_pool05_sha256": sha256_file(f05),
                           "results06_sha256": sha256_file(f06), "results07_sha256": sha256_file(f07)},
                   extra={"bootstrap": n_boot, "collapse_alpha": thr})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

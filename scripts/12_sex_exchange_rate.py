r"""12_sex_exchange_rate.py

Exchange rate statistics for the sex target (decision D043), mirroring script 08 for age. No model
fitting; reads the per resample results of scripts 06 (training minutes), 10 and 11.

1. people_equivalent.tsv: for every (alignment, N, K) of script 11, question (a), the number of rest
   only training people giving the same mean test AUC (interpolated in log N on the K = 1 curve),
   with a 95 percent bootstrap interval over resamples; censored values flagged.
2. people_equivalent_protocol.tsv: the same for question (b), the K task averaged protocol, against
   the rest only protocol on the same test people.
3. minutes_to_target.tsv: training EEG minutes needed to reach each target AUC, per (alignment, K),
   and the ratio to rest only.
4. collapse_rates.tsv: share of fits with ridge strength at or above the collapse threshold (D037)
   for scripts 10 and 11.

Inputs : outputs/06_task_diversity_ridge/results.tsv, outputs/10_sex_learning_curves/results.tsv,
         outputs/11_sex_task_diversity/results.tsv
Outputs: outputs/12_sex_exchange_rate/ (the files above, people_equivalent.png/.pdf, run_manifest.json)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\12_sex_exchange_rate.py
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
from physioml.curves import x_for_y  # noqa: E402
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def equivalents(r11, metric_k, metric_base, rng, n_boot):
    rows = []
    for align, d in r11.groupby("alignment"):
        base = d[d["k"] == 1].pivot(index="resample", columns="n", values=metric_base)
        ns = base.columns.to_numpy()
        for (n, k), cell in d.groupby(["n", "k"]):
            v = cell.set_index("resample")[metric_k if k > 1 else metric_base]
            est, flag = x_for_y(v.mean(), ns, base.mean().to_numpy(), increasing=True)
            boots = []
            for _ in range(n_boot):
                bi = rng.integers(0, len(base), len(base))
                vi = rng.integers(0, len(v), len(v))
                x, _ = x_for_y(v.to_numpy()[vi].mean(), ns, base.to_numpy()[bi].mean(axis=0), increasing=True)
                boots.append(x)
            lo, hi = np.nanquantile(boots, [.025, .975])
            rows.append({"alignment": align, "n": n, "k": k, "auc_mean": v.mean(), "people_equivalent": est,
                         "ci_low": lo, "ci_high": hi, "flag": flag, "people_equivalent_per_person": est / n})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    td, st = cfg["task_diversity"], cfg["sex_target"]
    seed, n_boot = int(cfg["seed"]), int(td["bootstrap"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    f06 = root / "06_task_diversity_ridge" / "results.tsv"
    f10 = root / "10_sex_learning_curves" / "results.tsv"
    f11 = root / "11_sex_task_diversity" / "results.tsv"
    r06, r10, r11 = (pd.read_csv(f, sep="\t") for f in (f06, f10, f11))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 12]))

    peq = equivalents(r11, "auc_a", "auc_a", rng, n_boot)
    peq.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")
    peq_b = equivalents(r11, "auc_b_averaged", "auc_b_rest_only", rng, n_boot)
    peq_b.to_csv(out / "people_equivalent_protocol.tsv", sep="\t", index=False, lineterminator="\n")

    minutes = r06[["alignment", "n", "resample", "k", "train_minutes"]]
    m = r11.merge(minutes, on=["alignment", "n", "resample", "k"], how="left")
    rows = []
    for (align, k), d in m.groupby(["alignment", "k"]):
        s = d.groupby("n").agg(auc=("auc_a", "mean"), minutes=("train_minutes", "mean"))
        for target in st["auc_targets"]:
            mins, flag = x_for_y(target, s["minutes"].to_numpy(), s["auc"].to_numpy(), increasing=True)
            rows.append({"alignment": align, "k": k, "target_auc": target,
                         "minutes": mins if flag == "interpolated" else float("nan"), "flag": flag})
    mt = pd.DataFrame(rows)
    ref = mt[mt["k"] == 1].set_index(["alignment", "target_auc"])["minutes"]
    mt["ratio_to_rest_only"] = mt.apply(lambda r: r["minutes"] / ref.loc[(r["alignment"], r["target_auc"])], axis=1)
    mt.to_csv(out / "minutes_to_target.tsv", sep="\t", index=False, lineterminator="\n")

    thr = float(td["collapse_alpha"])
    c10 = r10.assign(script="10", alignment="none", k=1).groupby(["script", "alignment", "n", "k"])["alpha"] \
        .apply(lambda a: float((a >= thr).mean()))
    c11 = r11.assign(script="11").groupby(["script", "alignment", "n", "k"])["alpha"].apply(lambda a: float((a >= thr).mean()))
    pd.concat([c10, c11]).rename("share_collapse").to_csv(out / "collapse_rates.tsv", sep="\t", lineterminator="\n")

    al = sorted(peq["alignment"].unique())
    fig, ax = plt.subplots(2, len(al), figsize=(5 * len(al), 8), squeeze=False)
    for row, (tab, ttl) in enumerate([(peq, "(a) test on resting state"), (peq_b, "(b) averaged protocol")]):
        for j, a_name in enumerate(al):
            for k in sorted(tab["k"].unique()):
                s = tab[(tab["alignment"] == a_name) & (tab["k"] == k)]
                ax[row, j].errorbar(s["n"], s["people_equivalent"],
                                    yerr=[np.clip(s["people_equivalent"] - s["ci_low"], 0, None),
                                          np.clip(s["ci_high"] - s["people_equivalent"], 0, None)],
                                    fmt="o-", capsize=3, label="rest only" if k == 1 else f"rest + {k - 1}")
            lim = [tab["n"].min() * .8, tab["n"].max() * 1.25]
            ax[row, j].plot(lim, lim, ls=":", color="grey")
            ax[row, j].set_xscale("log"); ax[row, j].set_yscale("log")
            ax[row, j].set_xlabel("Training people (N), with K tasks each")
            ax[row, j].set_ylabel("Equivalent rest only people (sex AUC)")
            ax[row, j].set_title(f"{ttl}; alignment: {a_name}", fontsize=9); ax[row, j].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"people_equivalent.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"results06_sha256": sha256_file(f06), "results10_sha256": sha256_file(f10),
                           "results11_sha256": sha256_file(f11)},
                   extra={"bootstrap": n_boot, "collapse_alpha": thr})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

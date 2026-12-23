r"""24_deep_exchange_rate.py

Exchange rate statistics for the ShallowNet task diversity experiment (decision D057), computed as
for the ridge models (scripts 08 and 12, D038, D039, D043). No model fitting. Seeds are averaged
within each training set before any statistic.

Per target (age: MAE, sex: AUC), on the results of script 23:
  people_equivalent.tsv           (a) rest only people giving the same mean metric as N people with
                                  K recordings, interpolated in log N on the K = 1 curve, with a
                                  bootstrap interval over resamples
  people_equivalent_protocol.tsv  (b) the same for the averaged protocol against the rest only
                                  protocol on the test people with every task
  paired_differences.tsv          K against K = 1 on identical people: mean difference, SE, share of
                                  training sets where K is better, for (a) and (b)
  minutes_to_target.tsv           training EEG minutes needed to reach the accuracy targets of config
                                  (task_diversity.mae_targets, sex_target.auc_targets), and the ratio to rest only
  people_equivalent.png/.pdf
  run_manifest.json

Inputs : outputs/23_deep_task_diversity/results.tsv
Usage (repository root):  .\.venv\Scripts\python.exe scripts\24_deep_exchange_rate.py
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

METRICS = {"age": ("mae_a", "mae_b_rest_only", "mae_b_averaged"),
           "sex": ("auc_a", "auc_b_rest_only", "auc_b_averaged")}


def equivalents(d, metric_k, metric_base, increasing, rng, n_boot):
    base = d[d["k"] == 1].pivot(index="resample", columns="n", values=metric_base)
    ns = base.columns.to_numpy()
    rows = []
    for (n, k), cell in d.groupby(["n", "k"]):
        v = cell.set_index("resample")[metric_k if k > 1 else metric_base]
        est, flag = x_for_y(v.mean(), ns, base.mean().to_numpy(), increasing=increasing)
        boots = []
        for _ in range(n_boot):
            bi = rng.integers(0, len(base), len(base))
            vi = rng.integers(0, len(v), len(v))
            boots.append(x_for_y(v.to_numpy()[vi].mean(), ns, base.to_numpy()[bi].mean(axis=0), increasing=increasing)[0])
        lo, hi = np.nanquantile(boots, [.025, .975])
        rows.append({"n": n, "k": k, "metric_mean": v.mean(), "people_equivalent": est, "ci_low": lo, "ci_high": hi,
                     "flag": flag, "people_equivalent_per_person": est / n})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    seed, n_boot = int(cfg["seed"]), int(cfg["task_diversity"]["bootstrap"])
    acc_targets = {"age": cfg["task_diversity"]["mae_targets"], "sex": cfg["sex_target"]["auc_targets"]}
    out = output_dir(__file__, args.out_root)
    f23 = REPO_ROOT / args.in_root / "23_deep_task_diversity" / "results.tsv"
    res = pd.read_csv(f23, sep="\t")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 24]))

    peq, peq_b, pdiff, mins = [], [], [], []
    for target, (m_a, m_br, m_ba) in METRICS.items():
        d = res[res["target"] == target]
        if d.empty:
            continue
        d = d.groupby(["n", "resample", "k"], as_index=False)[[m_a, m_br, m_ba, "train_minutes"]].mean()
        inc = target == "sex"
        peq.append(equivalents(d, m_a, m_a, inc, rng, n_boot).assign(target=target))
        peq_b.append(equivalents(d, m_ba, m_br, inc, rng, n_boot).assign(target=target))
        base = d[d["k"] == 1].set_index(["n", "resample"])
        for (n, k), cell in d[d["k"] > 1].groupby(["n", "k"]):
            c = cell.set_index(["n", "resample"])
            for q, col_k, col_1 in (("a", m_a, m_a), ("b", m_ba, m_br)):
                diff = (c[col_k] - base.loc[c.index, col_1]).to_numpy()
                better = diff > 0 if inc else diff < 0
                pdiff.append({"target": target, "question": q, "n": n, "k": k, "mean_diff": diff.mean(),
                              "se": diff.std(ddof=1) / np.sqrt(len(diff)), "share_k_better": float(better.mean()),
                              "n_pairs": len(diff)})
        for k, cell in d.groupby("k"):
            s = cell.groupby("n").agg(metric=(m_a, "mean"), minutes=("train_minutes", "mean"))
            for tgt in acc_targets[target]:
                mn, flag = x_for_y(tgt, s["minutes"].to_numpy(), s["metric"].to_numpy(), increasing=inc)
                mins.append({"target": target, "k": k, "accuracy_target": tgt,
                             "minutes": mn if flag == "interpolated" else float("nan"), "flag": flag})
    order = ["target", "n", "k"]
    peq = pd.concat(peq)[order + [c for c in pd.concat(peq).columns if c not in order]]
    peq_b = pd.concat(peq_b)[order + [c for c in pd.concat(peq_b).columns if c not in order]]
    peq.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")
    peq_b.to_csv(out / "people_equivalent_protocol.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(pdiff).to_csv(out / "paired_differences.tsv", sep="\t", index=False, lineterminator="\n")
    mt = pd.DataFrame(mins)
    ref = mt[mt["k"] == 1].set_index(["target", "accuracy_target"])["minutes"]
    mt["ratio_to_rest_only"] = [r.minutes / ref.loc[(r.target, r.accuracy_target)] for r in mt.itertuples()]
    mt.to_csv(out / "minutes_to_target.tsv", sep="\t", index=False, lineterminator="\n")

    targets = list(peq["target"].unique())
    fig, ax = plt.subplots(2, len(targets), figsize=(5 * len(targets), 8), squeeze=False)
    for row, (tab, ttl) in enumerate([(peq, "(a) test on resting state"), (peq_b, "(b) averaged protocol")]):
        for j, target in enumerate(targets):
            t = tab[tab["target"] == target]
            for k, s in t.groupby("k"):
                ax[row, j].errorbar(s["n"], s["people_equivalent"],
                                    yerr=[np.clip(s["people_equivalent"] - s["ci_low"], 0, None),
                                          np.clip(s["ci_high"] - s["people_equivalent"], 0, None)],
                                    fmt="o-", capsize=3, label="rest only" if k == 1 else f"rest + {k - 1}")
            lim = [t["n"].min() * .8, t["n"].max() * 1.25]
            ax[row, j].plot(lim, lim, ls=":", color="grey")
            ax[row, j].set_xscale("log"); ax[row, j].set_yscale("log")
            ax[row, j].set_xlabel("Training people (N), with K recordings each")
            ax[row, j].set_ylabel(f"Equivalent rest only people ({target})")
            ax[row, j].set_title(f"ShallowNet, {ttl}", fontsize=9); ax[row, j].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"people_equivalent.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root, inputs={"results23_sha256": sha256_file(f23)},
                   extra={"bootstrap": n_boot, "n_resamples": {t: int(res[res["target"] == t]["resample"].nunique())
                                                              for t in targets}})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

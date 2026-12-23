r"""29_exchange_rate_tier2.py

Exchange rates and the passive against active contrast for the Tier 2 experiment (decision D063).
No model fitting. All comparisons are paired: every design of a resample uses the same people.

Per target (age: MAE, lower is better; sex: AUC, higher is better), from script 28:
  people_equivalent.tsv   rest only people (random design, K = 1 curve) matching each design's mean,
                          with a 95 percent bootstrap interval: question (a) on the resting state test,
                          question (b) for the averaged protocol against the rest only protocol
  paired_differences.tsv  each design against rest only (K = 1) on the same people, (a) and (b):
                          mean difference, SE, share of resamples where the design is better
  active_vs_passive.tsv   rest + 2 active tasks against rest + 2 movies on the same people, (a) and (b),
                          and the difference in training minutes
  minutes_to_target.tsv   training minutes needed to reach the accuracy targets of config, ratio to rest only
  people_equivalent.png/.pdf
  run_manifest.json

Inputs : outputs/28_task_diversity_tier2/results.tsv
Usage (repository root):  .\.venv\Scripts\python.exe scripts\29_exchange_rate_tier2.py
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
from physioml.curves import people_equivalent, x_for_y  # noqa: E402
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def label(design, k):
    return {"passive": "rest + 2 movies", "active": "rest + 2 active tasks"}.get(design, f"random, K = {k}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    seed, n_boot = int(cfg["seed"]), int(cfg["task_diversity"]["bootstrap"])
    acc_targets = {"age": cfg["task_diversity"]["mae_targets"], "sex": cfg["sex_target"]["auc_targets"]}
    out = output_dir(__file__, args.out_root)
    f28 = REPO_ROOT / args.in_root / "28_task_diversity_tier2" / "results.tsv"
    res = pd.read_csv(f28, sep="\t")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 29]))

    pe, pdiff, avp, mins = [], [], [], []
    for target, d in res.groupby("target"):
        inc = target == "sex"
        better = (lambda x: x > 0) if inc else (lambda x: x < 0)
        rest = d[(d["design"] == "random") & (d["k"] == 1)].set_index(["n", "resample"])
        base_a = rest["metric_a"].unstack("n")
        base_b = rest["metric_b_rest_only"].unstack("n")
        for (design, n, k), cell in d.groupby(["design", "n", "k"]):
            c = cell.set_index(["n", "resample"])
            for q, col, base, col_1 in (("a", "metric_a", base_a, "metric_a"),
                                        ("b", "metric_b_averaged", base_b, "metric_b_rest_only")):
                est, lo, hi, flag = people_equivalent(c[col].to_numpy(), base, inc, rng, n_boot)
                pe.append({"target": target, "question": q, "design": design, "n": n, "k": k, "metric_mean": c[col].mean(),
                           "people_equivalent": est, "ci_low": lo, "ci_high": hi, "flag": flag,
                           "people_equivalent_per_person": est / n})
                if not (design == "random" and k == 1):
                    diff = (c[col] - rest.loc[c.index, col_1]).to_numpy()
                    pdiff.append({"target": target, "question": q, "design": design, "n": n, "k": k,
                                  "mean_diff": diff.mean(), "se": diff.std(ddof=1) / np.sqrt(len(diff)),
                                  "share_better": float(better(diff).mean()), "n_pairs": len(diff)})
        act = d[d["design"] == "active"].set_index(["n", "resample"])
        pas = d[d["design"] == "passive"].set_index(["n", "resample"]).loc[act.index]
        for n in sorted(act.index.get_level_values("n").unique()):
            for q, col in (("a", "metric_a"), ("b", "metric_b_averaged")):
                diff = (act.loc[n, col] - pas.loc[n, col]).to_numpy()
                avp.append({"target": target, "question": q, "n": n, "active_mean": act.loc[n, col].mean(),
                            "passive_mean": pas.loc[n, col].mean(), "mean_diff_active_minus_passive": diff.mean(),
                            "se": diff.std(ddof=1) / np.sqrt(len(diff)), "share_active_better": float(better(diff).mean()),
                            "extra_minutes_per_person_active": float((act.loc[n, "train_minutes"] - pas.loc[n, "train_minutes"]).mean() / n)})
        for (design, k), cell in d.groupby(["design", "k"]):
            s = cell.groupby("n").agg(metric=("metric_a", "mean"), minutes=("train_minutes", "mean"))
            for tgt in acc_targets[target]:
                mn, flag = x_for_y(tgt, s["minutes"].to_numpy(), s["metric"].to_numpy(), increasing=inc)
                mins.append({"target": target, "design": design, "k": k, "accuracy_target": tgt,
                             "minutes": mn if flag == "interpolated" else float("nan"), "flag": flag})
    pe, mt = pd.DataFrame(pe), pd.DataFrame(mins)
    ref = mt[(mt["design"] == "random") & (mt["k"] == 1)].set_index(["target", "accuracy_target"])["minutes"]
    mt["ratio_to_rest_only"] = [r.minutes / ref.loc[(r.target, r.accuracy_target)] for r in mt.itertuples()]
    pe.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(pdiff).to_csv(out / "paired_differences.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(avp).to_csv(out / "active_vs_passive.tsv", sep="\t", index=False, lineterminator="\n")
    mt.to_csv(out / "minutes_to_target.tsv", sep="\t", index=False, lineterminator="\n")

    targets = sorted(pe["target"].unique())
    fig, ax = plt.subplots(2, len(targets), figsize=(5 * len(targets), 8), squeeze=False)
    for i, q in enumerate(("a", "b")):
        for j, target in enumerate(targets):
            t = pe[(pe["target"] == target) & (pe["question"] == q)]
            for (design, k), s in t.groupby(["design", "k"]):
                if design == "random" and k == 1:
                    continue
                y_ = s["people_equivalent_per_person"]
                ax[i, j].errorbar(s["n"], y_, yerr=[np.clip(y_ - s["ci_low"] / s["n"], 0, None),
                                                    np.clip(s["ci_high"] / s["n"] - y_, 0, None)],
                                  fmt="o-" if design == "random" else "s--", capsize=2, label=label(design, k))
            ax[i, j].axhline(1, color="grey", ls=":")
            ax[i, j].set_xscale("log"); ax[i, j].set_xlabel("Training people (N)")
            ax[i, j].set_ylabel(f"Rest only people per person ({target})")
            ax[i, j].set_title(f"Tier 2, question ({q})", fontsize=9); ax[i, j].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"people_equivalent.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root, inputs={"results28_sha256": sha256_file(f28)},
                   extra={"bootstrap": n_boot})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

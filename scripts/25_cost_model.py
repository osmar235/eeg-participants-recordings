r"""25_cost_model.py

Cost model sensitivity analysis of decision D030 (implemented under D058). No model fitting.

A design with N people and K recordings each costs N x (c + m_K), where m_K is the mean recording
time per person with K recordings (minutes, from the training sets of record) and c is a fixed cost
per person expressed in minutes of recording (recruitment, consent, scheduling, cap preparation,
compensation). The rest only design that reaches the same accuracy uses PE people (the people
equivalent of record) and costs PE x (c + m_1). Hence:
  cost ratio  = N (c + m_K) / (PE (c + m_1))   (below 1: the K recording design is cheaper)
  break even  = c* = (N m_K - PE m_1) / (PE - N) when PE > N: recording K tasks is cheaper whenever
                a person costs more than c* minutes of recording (0 when cheaper at any cost);
                never cheaper (inf) when PE <= N
  ceiling     = N / PE, the cost ratio as c grows without bound (the largest possible saving is 1 - N/PE)
The 95 percent intervals use the bootstrap interval of the people equivalent: since D075 the
two level interval of script 31 (training sets and test people resampled, scheme train_test_paired,
D067) with its censoring flag; before D075 the training set interval of scripts 08, 12 and 24. When the people
equivalent is outside the grid of the rest only curve (flag above_grid or below_grid, for example
every K at the largest N), it is only a bound, so the break even and the ceiling are not estimable
and are left empty; the cost ratio table keeps those rows with their flag.
Question (b) also adds m_K - m_1 minutes for every person measured after training; that deployment
cost is reported (extra_minutes_per_assessed_person) but not included in the ratio.

Sources (all of record, D075): people equivalents from outputs/31_uncertainty/people_equivalent.tsv,
Tier 1, random design, questions a and b (protocol C): ridge on spectra (both targets, both questions;
question b for age is now included) and ShallowNet (its rerun with predictions, D070, which carries
the two level interval). Minutes per person: outputs/06_task_diversity_ridge/results.tsv (ridge) and
outputs/23_deep_task_diversity/results.tsv (ShallowNet). The ShallowNet question (a) rows are kept for
completeness, but D073 showed that its training side gain came from extra updates, so they do not
price the recordings themselves.
Outputs: outputs/25_cost_model/
  break_even.tsv    one row per (model, target, question, alignment, N, K)
  cost_ratio.tsv    the same rows crossed with config cost_model.person_cost_minutes
  break_even.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\25_cost_model.py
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


def break_even(n, pe, m_k, m_1):
    """Person cost above which K recordings are cheaper; 0 = cheaper at any cost, inf = never cheaper."""
    return max((n * m_k - pe * m_1) / (pe - n), 0.0) if pe > n else np.inf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    grid = [float(c) for c in cfg["cost_model"]["person_cost_minutes"]]
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root

    files = {"r06": root / "06_task_diversity_ridge" / "results.tsv",
             "r23": root / "23_deep_task_diversity" / "results.tsv",
             "pe31": root / "31_uncertainty" / "people_equivalent.tsv"}
    r06 = pd.read_csv(files["r06"], sep="\t")
    r06 = r06[r06["alignment"] == r06["alignment"].iloc[0]]      # minutes do not depend on the alignment
    r23 = pd.read_csv(files["r23"], sep="\t")
    r23 = r23[r23["target"] == r23["target"].iloc[0]]            # nor on the target
    mpp = {"ridge_spectra": (r06.groupby(["n", "k"])["train_minutes"].mean() / r06.groupby(["n", "k"])["n"].first()),
           "shallownet": (r23.groupby(["n", "k"])["train_minutes"].mean() / r23.groupby(["n", "k"])["n"].first())}

    p31 = pd.read_csv(files["pe31"], sep="\t")
    p31 = p31[(p31["experiment"] == "tier1") & (p31["design"] == "random") & p31["question"].isin(["a", "b_C"])
              & p31["model"].isin(["ridge_spectra", "shallownet_predictions"])]
    pe = p31.assign(model=p31["model"].replace({"shallownet_predictions": "shallownet"}),
                    question=p31["question"].replace({"b_C": "b"}), alignment="indicator",
                    ci_low=p31["ci_low_train_test_paired"], ci_high=p31["ci_high_train_test_paired"],
                    ci_censored=p31["censored_train_test_paired"])
    pe = pe[pe["k"] > 1]

    rows, ratios = [], []
    for r in pe.itertuples():
        m_k, m_1 = float(mpp[r.model].loc[(r.n, r.k)]), float(mpp[r.model].loc[(r.n, 1)])
        ok = r.flag == "interpolated"
        be = break_even(r.n, r.people_equivalent, m_k, m_1) if ok else np.nan
        be_hi = break_even(r.n, r.ci_low, m_k, m_1) if ok else np.nan   # fewer equivalent people: higher break even
        be_lo = break_even(r.n, r.ci_high, m_k, m_1) if ok else np.nan
        rows.append({"model": r.model, "target": r.target, "question": r.question, "alignment": r.alignment,
                     "n": r.n, "k": r.k, "minutes_per_person_k": m_k, "minutes_per_person_1": m_1,
                     "people_equivalent": r.people_equivalent, "pe_ci_low": r.ci_low, "pe_ci_high": r.ci_high,
                     "pe_flag": r.flag, "pe_ci_censored": bool(r.ci_censored), "break_even_person_cost": be, "break_even_ci_low": be_lo,
                     "break_even_ci_high": be_hi, "ceiling_cost_ratio": r.n / r.people_equivalent if ok else np.nan,
                     "extra_minutes_per_assessed_person": (m_k - m_1) if r.question == "b" else 0.0})
        for c in grid:
            ratios.append({"model": r.model, "target": r.target, "question": r.question, "alignment": r.alignment,
                           "n": r.n, "k": r.k, "person_cost_minutes": c,
                           "cost_ratio": r.n * (c + m_k) / (r.people_equivalent * (c + m_1)),
                           "cost_ratio_ci_low": r.n * (c + m_k) / (r.ci_high * (c + m_1)),
                           "cost_ratio_ci_high": r.n * (c + m_k) / (r.ci_low * (c + m_1)), "pe_flag": r.flag})
    be = pd.DataFrame(rows)
    be.to_csv(out / "break_even.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(ratios).to_csv(out / "cost_ratio.tsv", sep="\t", index=False, lineterminator="\n")

    panels = be[["model", "target", "question"]].drop_duplicates().to_records(index=False)
    fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), squeeze=False)
    for axi, (model, target, q) in zip(ax[0], panels):
        d = be[(be["model"] == model) & (be["target"] == target) & (be["question"] == q)]
        d = d[d["alignment"] == d["alignment"].iloc[0]]
        for k, s in d.groupby("k"):
            y = s["break_even_person_cost"].replace(np.inf, np.nan).clip(lower=0.1)
            axi.plot(s["n"], y, "o-", label=f"K = {k}")
        axi.set_xscale("log")
        if (np.isfinite(d["break_even_person_cost"]) & (d["break_even_person_cost"] > 0)).any():
            axi.set_yscale("log")
        else:
            axi.text(.5, .5, "never cheaper\n(people equivalent not above N)", ha="center", va="center",
                     transform=axi.transAxes, fontsize=8)
        axi.set_xlabel("Training people (N)"); axi.set_ylabel("Break even cost per person (minutes)")
        axi.set_title(f"{model}, {target}, ({q})", fontsize=8); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"break_even.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root, inputs={f"{k}_sha256": sha256_file(f) for k, f in files.items()},
                   extra={"person_cost_minutes": grid})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

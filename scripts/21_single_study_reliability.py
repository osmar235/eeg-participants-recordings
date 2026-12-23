r"""21_single_study_reliability.py

Single study reliability of record (decision D054): what one study of N people can expect, as
opposed to the mean learning curve. No model fitting; reads the per study results of the learning
curve scripts, which all share the training people of script 04 and its fixed 600 person test set.

A study is one training set (ridge models: one resample) or one trained network (deep networks:
one resample and one random start, because a single study trains one network).
Per (model, target, N):
  age: mean, SD, 2.5 and 97.5 percentiles of test MAE; share of studies whose MAE is worse than
       predicting the training people's mean age for everyone (the reference MAE recorded by script
       04 for the same training people); share of studies with negative test R2
  sex: the same summaries of test AUC; share of studies with AUC at or below chance (0.5)
  ridge models also: share of studies whose fit collapsed to the mean (D037)

Inputs : outputs/04_learning_curves_ridge/results.tsv, outputs/10_sex_learning_curves/results.tsv,
         outputs/16_learning_curves_cov/results.tsv, outputs/20_learning_curves_spectra19/results.tsv,
         and the script 19 results named in config model_comparison.deep_sources (missing ones skipped)
Outputs: outputs/21_single_study_reliability/
  reliability.tsv            one row per (model, target, N)
  single_study_reliability.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\21_single_study_reliability.py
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

CHANCE_AUC = 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    thr = float(cfg["task_diversity"]["collapse_alpha"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root

    files = {"04": root / "04_learning_curves_ridge" / "results.tsv",
             "10": root / "10_sex_learning_curves" / "results.tsv",
             "16": root / "16_learning_curves_cov" / "results.tsv",
             "20": root / "20_learning_curves_spectra19" / "results.tsv"}
    r04 = pd.read_csv(files["04"], sep="\t")
    ref = r04.set_index(["n", "resample"])["mae_reference_mean"]
    studies = [r04.assign(model="spectra_ridge", target="age", collapse=r04["alpha"] >= thr),
               pd.read_csv(files["10"], sep="\t").assign(model="spectra_ridge", target="sex")]
    studies[1]["collapse"] = studies[1]["alpha"] >= thr
    for key, name in (("16", "covariance_ridge"), ("20", "spectra19_ridge")):
        if files[key].exists():
            r = pd.read_csv(files[key], sep="\t")
            studies.append(r.assign(model=name, collapse=r["alpha"] >= thr))
        else:
            del files[key]
    for name, rel in cfg["model_comparison"]["deep_sources"].items():
        f = root / rel / "results.tsv"
        if f.exists():
            files[name] = f
            studies.append(pd.read_csv(f, sep="\t").assign(model=name, collapse=np.nan))
    df = pd.concat(studies, ignore_index=True)

    rows = []
    for (model, target, n), g in df.groupby(["model", "target", "n"], sort=False):
        col = "mae" if target == "age" else "auc"
        v = g[col].astype(float)
        row = {"model": model, "target": target, "n": n, "metric": col, "n_studies": len(g),
               "mean": v.mean(), "sd": v.std(ddof=1), "p2_5": v.quantile(.025), "p97_5": v.quantile(.975),
               "half_width_95": (v.quantile(.975) - v.quantile(.025)) / 2}
        if target == "age":
            r_ref = ref.loc[list(zip(g["n"], g["resample"]))].to_numpy()
            row["share_worse_than_reference"] = float((v.to_numpy() > r_ref).mean())
            row["share_negative_r2"] = float((g["r2"] < 0).mean())
        else:
            row["share_at_or_below_chance"] = float((v <= CHANCE_AUC).mean())
        row["share_collapse"] = float(g["collapse"].astype(float).mean()) if g["collapse"].notna().any() else np.nan
        rows.append(row)
    rel = pd.DataFrame(rows).sort_values(["target", "model", "n"])
    rel.to_csv(out / "reliability.tsv", sep="\t", index=False, lineterminator="\n")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, (target, col, lab) in zip(ax, [("age", "share_worse_than_reference",
                                             "Share of studies worse than the mean age"),
                                            ("sex", "share_at_or_below_chance",
                                             "Share of studies with AUC at or below 0.5")]):
        for model, s in rel[rel["target"] == target].groupby("model"):
            axi.plot(s["n"], s[col], "o-", label=model)
        grid = sorted(rel["n"].unique())
        axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
        axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab); axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"single_study_reliability.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={f"results{k}_sha256": sha256_file(f) for k, f in files.items()},
                   extra={"models": sorted(rel["model"].unique().tolist()), "chance_auc": CHANCE_AUC,
                          "collapse_alpha": thr})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

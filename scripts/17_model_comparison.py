r"""17_model_comparison.py

Paired comparison of models trained on identical people (decisions D050, D052). Reference: ridge on
log spectra, 129 channels (script 04 for age, script 10 for sex). Compared, when their results exist:
ridge on log spectra of the 19 channel subset (script 20, channel control), ridge on filterbank
covariance (script 16), and the deep network runs of script 19 (base folder and the variant
subfolders listed in config model_comparison.deep_sources; seeds are averaged within each resample
before pairing). No model fitting.

For every (model, target, N): mean metric, paired difference with the reference over the shared
resamples (SE, share of resamples where the model is better), ratio of spreads (SD), collapse
rates for ridge models, and the people equivalent of the model's mean on the reference curve with a
95 percent bootstrap interval.

Inputs : outputs/04_learning_curves_ridge/results.tsv, outputs/10_sex_learning_curves/results.tsv,
         outputs/16_learning_curves_cov/results.tsv; optional: outputs/20_learning_curves_spectra19/results.tsv
         and the script 19 results named in config model_comparison.deep_sources
Outputs: outputs/17_model_comparison/ (comparison.tsv, model_comparison.png/.pdf, run_manifest.json)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\17_model_comparison.py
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    seed, n_boot = int(cfg["seed"]), int(cfg["task_diversity"]["bootstrap"])
    thr = float(cfg["task_diversity"]["collapse_alpha"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    files = {"04": root / "04_learning_curves_ridge" / "results.tsv", "10": root / "10_sex_learning_curves" / "results.tsv",
             "16": root / "16_learning_curves_cov" / "results.tsv", "20": root / "20_learning_curves_spectra19" / "results.tsv"}
    r04, r10, r16 = (pd.read_csv(files[k], sep="\t") for k in ("04", "10", "16"))

    long = [r04.assign(model="spectra_ridge", target="age", value=r04["mae"], collapse=r04["alpha"] >= thr),
            r10.assign(model="spectra_ridge", target="sex", value=r10["auc"], collapse=r10["alpha"] >= thr)]
    ridge_more = [("16", "covariance_ridge")]
    if files["20"].exists():
        ridge_more.insert(0, ("20", "spectra19_ridge"))
    used = ["04", "10"] + [k for k, _ in ridge_more]
    for key, name in ridge_more:
        r = pd.read_csv(files[key], sep="\t")
        for t, col in (("age", "mae"), ("sex", "auc")):
            d = r[r["target"] == t]
            long.append(d.assign(model=name, value=d[col], collapse=d["alpha"] >= thr))
    for name, rel in cfg["model_comparison"]["deep_sources"].items():
        f = root / rel / "results.tsv"
        if not f.exists():
            continue
        files[name] = f
        used.append(name)
        r19 = pd.read_csv(f, sep="\t")
        for t, col in (("age", "mae"), ("sex", "auc")):
            d = r19[r19["target"] == t].groupby(["n", "resample"], as_index=False)[col].mean()
            long.append(d.assign(model=name, target=t, value=d[col], collapse=np.nan))
    df = pd.concat([d[["model", "target", "n", "resample", "value", "collapse"]] for d in long], ignore_index=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))

    rows = []
    for t in ("age", "sex"):
        ref = df[(df["model"] == "spectra_ridge") & (df["target"] == t)].pivot(index="resample", columns="n", values="value")
        ns = ref.columns.to_numpy()
        better = (lambda d: d < 0) if t == "age" else (lambda d: d > 0)
        for model in df["model"].unique():
            for n, g in df[(df["model"] == model) & (df["target"] == t)].groupby("n"):
                v = g.set_index("resample")["value"]
                shared = v.index.intersection(ref.index)
                d = v.loc[shared] - ref.loc[shared, n]
                est, flag = x_for_y(v.mean(), ns, ref.mean().to_numpy(), increasing=(t == "sex"))
                boots = []
                for _ in range(n_boot):
                    bi = rng.integers(0, len(ref), len(ref)); vi = rng.integers(0, len(v), len(v))
                    boots.append(x_for_y(v.to_numpy()[vi].mean(), ns, ref.to_numpy()[bi].mean(axis=0),
                                         increasing=(t == "sex"))[0])
                lo, hi = np.nanquantile(boots, [.025, .975])
                rows.append({"model": model, "target": t, "n": n, "metric": "mae" if t == "age" else "auc",
                             "mean": v.mean(), "sd": v.std(ddof=1), "sd_ratio_to_reference": v.std(ddof=1) / ref[n].std(ddof=1),
                             "paired_diff_vs_reference": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
                             "share_better_than_reference": float(better(d).mean()), "n_pairs": len(d),
                             "people_equivalent": est, "pe_ci_low": lo, "pe_ci_high": hi, "pe_flag": flag,
                             "share_collapse": g["collapse"].astype(float).mean() if g["collapse"].notna().any() else np.nan})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparison.tsv", sep="\t", index=False, lineterminator="\n")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axi, t, lab in zip(ax, ("age", "sex"), ("Test MAE (years)", "Test AUC (sex)")):
        for model in comp["model"].unique():
            s = comp[(comp["model"] == model) & (comp["target"] == t)]
            axi.plot(s["n"], s["mean"], "o-", label=model)
        grid = sorted(comp["n"].unique())
        axi.set_xscale("log"); axi.set_xticks(grid); axi.set_xticklabels([str(n) for n in grid]); axi.minorticks_off()
        axi.set_xlabel("Training participants (N)"); axi.set_ylabel(lab); axi.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"model_comparison.{ext}", dpi=200)
    write_manifest(out, __file__, args.out_root,
                   inputs={f"results{k}_sha256": sha256_file(files[k]) for k in used},
                   extra={"models": sorted(comp["model"].unique().tolist()), "bootstrap": n_boot})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

r"""35_shallownet_schedule.py

ShallowNet learning curves by training length (decision D074). No model fitting: it reads the
script 19 runs listed in config shallownet_schedule.sources (35 epochs, the protocol of record, and
the longer variants). Only the random start in config shallownet_schedule.seed and the resamples
present in every schedule are used, so every schedule starts from the same initial weights on the
same training people (paired comparison).

Per target, N and schedule: mean test metric (age MAE, sex AUC) and mean final training loss; gains
(positive = better) against 35 epochs and against the next shorter schedule, with 95 percent
bootstrap intervals over training sets (config uncertainty.bootstrap) and the share of training sets
that improved. The schedule used for the model comparison of the paper is fixed by D074 before the
results are seen (the longest one); the others are reported as the path to it.

Inputs : script 19 results named in config shallownet_schedule.sources
Outputs: outputs/35_shallownet_schedule/
  schedule.tsv            one row per (target, N, epochs)
  schedule.png/.pdf       test metric and final training loss against epochs, one line per N
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\35_shallownet_schedule.py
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    sc = cfg["shallownet_schedule"]
    seed_run, n_boot = int(sc["seed"]), int(cfg["uncertainty"]["bootstrap"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg["seed"]), 35]))

    runs, inputs = {}, {}
    for ep, rel in sorted(sc["sources"].items(), key=lambda kv: int(kv[0])):
        f = root / rel / "results.tsv"
        if not f.exists():
            print(f"{ep} epochs: {rel} missing, skipped")
            continue
        d = pd.read_csv(f, sep="\t")
        runs[int(ep)] = d[d["seed"] == seed_run]
        inputs[f"results_{ep}_sha256"] = sha256_file(f)
    eps = sorted(runs)
    rows = []
    for target, col in (("age", "mae"), ("sex", "auc")):
        sign = -1.0 if target == "age" else 1.0
        tabs = {e: runs[e][runs[e]["target"] == target].set_index(["n", "resample"]) for e in eps}
        common = sorted(set.intersection(*[set(t.index) for t in tabs.values()]))
        for n in sorted({k[0] for k in common}):
            res = [r for (nn, r) in common if nn == n]
            idx = [(n, r) for r in res]
            for j, e in enumerate(eps):
                v = tabs[e].loc[idx, col].to_numpy(float)
                row = {"target": target, "metric": col, "n": n, "epochs": e, "n_training_sets": len(res),
                       "mean": v.mean(), "study_p2_5": np.quantile(v, .025), "study_p97_5": np.quantile(v, .975),
                       "final_loss_mean": tabs[e].loc[idx, "final_loss"].mean()}
                for lab, e0 in (("vs_35", eps[0]), ("vs_previous", eps[j - 1] if j else None)):
                    if e0 is None or e0 == e:
                        continue
                    g = sign * (v - tabs[e0].loc[idx, col].to_numpy(float))
                    b = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(n_boot)]
                    row.update({f"gain_{lab}": g.mean(), f"gain_{lab}_ci_low": np.quantile(b, .025),
                                f"gain_{lab}_ci_high": np.quantile(b, .975), f"share_better_{lab}": float((g > 0).mean())})
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "schedule.tsv", sep="\t", index=False, lineterminator="\n")

    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for j, (target, lab) in enumerate((("age", "Test MAE (years)"), ("sex", "Test AUC (sex)"))):
        for n, s in tab[tab["target"] == target].groupby("n"):
            ax[0, j].plot(s["epochs"], s["mean"], "o-", ms=3, label=f"N = {n}")
            ax[1, j].plot(s["epochs"], s["final_loss_mean"], "o-", ms=3, label=f"N = {n}")
        for i, yl in enumerate((lab, "Final training loss")):
            ax[i, j].set_xscale("log"); ax[i, j].set_xticks(eps); ax[i, j].set_xticklabels([str(e) for e in eps])
            ax[i, j].minorticks_off(); ax[i, j].set_xlabel("Training epochs"); ax[i, j].set_ylabel(yl)
            ax[i, j].set_title(f"ShallowNet, {target}", fontsize=9); ax[i, j].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"schedule.{ext}", dpi=200)
    write_manifest(out, __file__, args.out_root, inputs=inputs,
                   extra={"epochs": eps, "seed": seed_run, "bootstrap": n_boot})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

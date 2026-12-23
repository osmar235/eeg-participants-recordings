r"""33_complete_case.py

Do the people with every recording of a tier differ from those without (decision D069)? The task
experiments use only people with every tier recording (Tier 1: 1,601 training and 445 test people;
Tier 2: 1,001 and 274), so their estimates are conditional on completing the protocol. No new fits.

1. Characteristics: among the people of the learning curve sample (script 03, the 2,663 people with
   usable resting state), complete against incomplete, separately for the training pool and the
   fixed test set of script 04: age (mean, SD, median), share female, minutes of usable resting
   state (eyes open plus eyes closed, script 03), and release. Standardized mean differences (SMD; |SMD| above
   0.1 is the usual flag) and a chi square test across releases.
2. Exclusions: why recordings were missing or excluded, per task (scripts 05 and 27).
3. Accuracy: the rest only models of each tier (K = 1, script 30) scored separately on the test
   people with and without every tier recording, per training set; mean difference and the share of
   training sets in which the complete test people were predicted better. Age differs between the
   groups, so the MAE is also reported within the age bands of config age_coverage.test_bands.

Inputs : outputs/03_features_rest_logpsd/participants_features.tsv; outputs/04_learning_curves_ridge/test_set.tsv;
         outputs/05_features_tasks_logpsd/ (task_pool, recordings, exclusions);
         outputs/27_features_active_tasks/ (recordings, exclusions); outputs/30_ridge_predictions/
Outputs: outputs/33_complete_case/
  characteristics.tsv   one row per (tier, set, group) with the summaries
  differences.tsv       SMD per (tier, set, variable) and the release test
  exclusions.tsv        counts per (source, task, reason)
  accuracy.tsv          per (tier, target, N): complete against incomplete test people
  accuracy_by_age.tsv   age MAE per (tier, N, band, group)
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\33_complete_case.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.metrics import auc  # noqa: E402
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402


def smd(x1, x0):
    s = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2)
    return float((np.mean(x1) - np.mean(x0)) / s) if s > 0 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    tiers = {"tier1": list(cfg["task_diversity"]["tiers"]["tier1"]), "tier2": list(cfg["tier2"]["tasks"])}
    bands = list(cfg["age_coverage"]["test_bands"])
    pos = cfg["sex_target"]["positive_class"]
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    in05, in27, in30 = root / "05_features_tasks_logpsd", root / "27_features_active_tasks", root / "30_ridge_predictions"
    files = {"participants03": root / "03_features_rest_logpsd" / "participants_features.tsv",
             "test_set04": root / "04_learning_curves_ridge" / "test_set.tsv",
             "task_pool05": in05 / "task_pool.tsv", "recordings05": in05 / "recordings.tsv",
             "exclusions05": in05 / "exclusions.tsv", "recordings27": in27 / "recordings.tsv",
             "exclusions27": in27 / "exclusions.tsv", "fits30": in30 / "fits.tsv"}

    rec = pd.concat([pd.read_csv(files["recordings05"], sep="\t", dtype={"participant_id": str}),
                     pd.read_csv(files["recordings27"], sep="\t", dtype={"participant_id": str})], ignore_index=True)
    have = set(zip(rec["participant_id"], rec["task"]))
    people = pd.read_csv(files["participants03"], sep="\t", dtype={"participant_id": str}).set_index("participant_id")
    test_ids = set(pd.read_csv(files["test_set04"], sep="\t", dtype={"participant_id": str})["participant_id"])
    people["rest_minutes"] = (people["seconds_eyes_open"] + people["seconds_eyes_closed"]) / 60
    people["female"] = (people["sex"].astype(str) == pos).astype(float)
    people["set"] = np.where(people.index.isin(test_ids), "test", "training_pool")
    print(f"Learning curve sample: {len(people)} people ({(people['set'] == 'test').sum()} test)")

    char, diff = [], []
    for tier, tasks in tiers.items():
        people[f"complete_{tier}"] = [all((i, t) in have for t in tasks) for i in people.index]
        for st, d in people.groupby("set"):
            g1, g0 = d[d[f"complete_{tier}"]], d[~d[f"complete_{tier}"]]
            for lab, g in (("complete", g1), ("incomplete", g0)):
                char.append({"tier": tier, "set": st, "group": lab, "n": len(g), "age_mean": g["age"].mean(),
                             "age_sd": g["age"].std(), "age_median": g["age"].median(), "share_female": g["female"].mean(),
                             "rest_minutes_mean": g["rest_minutes"].mean(),
                             **{f"share_{r}": float((g["release"] == r).mean()) for r in sorted(people["release"].unique())}})
            for var in ("age", "female", "rest_minutes"):
                diff.append({"tier": tier, "set": st, "variable": var, "n_complete": len(g1), "n_incomplete": len(g0),
                             "smd_complete_minus_incomplete": smd(g1[var].to_numpy(float), g0[var].to_numpy(float))})
            ct = pd.crosstab(d["release"], d[f"complete_{tier}"])
            chi2, p, dof, _ = chi2_contingency(ct)
            diff.append({"tier": tier, "set": st, "variable": "release", "n_complete": len(g1), "n_incomplete": len(g0),
                         "chi2": chi2, "dof": dof, "p_value": p,
                         "cramers_v": float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))})
    pd.DataFrame(char).to_csv(out / "characteristics.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(diff).to_csv(out / "differences.tsv", sep="\t", index=False, lineterminator="\n")

    ex = []
    for src in ("exclusions05", "exclusions27"):
        e = pd.read_csv(files[src], sep="\t")
        e["reason"] = e["reason"].astype(str).str.replace(r"^[0-9.]+ s below", "seconds below", regex=True)
        e["reason"] = e["reason"].str.replace(r"^\d+ of (\d+) runs", r"some of \1 runs", regex=True)
        ex.append(e.groupby(["task", "reason"]).size().rename("n").reset_index().assign(source=src))
    pd.concat(ex)[["source", "task", "reason", "n"]].to_csv(out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")

    acc, acc_age = [], []
    if files["fits30"].exists():
        fits = pd.read_csv(files["fits30"], sep="\t")
        for tier, fe in fits.groupby("experiment"):
            keys = pd.read_csv(in30 / f"keys_{tier}.tsv", sep="\t", dtype={"participant_id": str})
            ka = keys[keys["set"] == "a"]
            complete = people.loc[ka["participant_id"], f"complete_{tier}"].to_numpy(bool)
            with np.load(in30 / f"predictions_{tier}.npz") as z:
                P = z["P"]
            fe = fe[(fe["design"] == "random") & (fe["k"] == 1)]
            for (target, n), g in fe.groupby(["target", "n"]):
                pa = P[np.ix_(g["row"].to_numpy(), ka["col"].to_numpy())]
                y = ka["age" if target == "age" else "sex01"].to_numpy(float)
                if target == "age":
                    e = np.abs(pa - y[None, :])
                    m1, m0 = e[:, complete].mean(axis=1), e[:, ~complete].mean(axis=1)
                    better = m1 < m0
                    b = np.digitize(y, bands[1:-1])
                    for bi in range(len(bands) - 1):
                        for lab, msk in (("complete", complete), ("incomplete", ~complete)):
                            sel = msk & (b == bi)
                            acc_age.append({"tier": tier, "n": n, "band": f"{bands[bi]} to {bands[bi + 1]}", "group": lab,
                                            "n_people": int(sel.sum()),
                                            "mae_mean": float(e[:, sel].mean()) if sel.any() else np.nan})
                else:
                    m1 = np.array([auc(y[complete], p[complete]) for p in pa])
                    m0 = np.array([auc(y[~complete], p[~complete]) for p in pa])
                    better = m1 > m0
                d = m1 - m0
                acc.append({"tier": tier, "target": target, "n": n, "metric": "mae" if target == "age" else "auc",
                            "n_test_complete": int(complete.sum()), "n_test_incomplete": int((~complete).sum()),
                            "mean_complete": m1.mean(), "mean_incomplete": m0.mean(), "mean_diff": d.mean(),
                            "se": d.std(ddof=1) / np.sqrt(len(d)), "share_complete_better": float(better.mean()),
                            "n_training_sets": len(d)})
            del P
    pd.DataFrame(acc).to_csv(out / "accuracy.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(acc_age).to_csv(out / "accuracy_by_age.tsv", sep="\t", index=False, lineterminator="\n")

    write_manifest(out, __file__, args.out_root,
                   inputs={f"{k}_sha256": sha256_file(f) for k, f in files.items() if f.exists()})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

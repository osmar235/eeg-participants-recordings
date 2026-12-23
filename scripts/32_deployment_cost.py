r"""32_deployment_cost.py

Extends the cost model of script 25 (D030, D058) to the people assessed after training (decision
D068). No model fitting.

Protocol C trains on N people with K recordings each and measures every later person with the same
K recordings (predictions averaged); protocol A trains on rest only people and measures later people
with resting state. At equal accuracy on the question b test people, A needs PE_C training people
(the people equivalent of protocol C, script 31). With c the fixed cost of one training person in
minutes of recording, m_K and m_1 the training minutes per person, t_K and t_1 the recording minutes
per assessed person, and T the number of people assessed after training:
  cost C = N (c + m_K) + T t_K          cost A = PE_C (c + m_1) + T t_1
  training saving S(c) = PE_C (c + m_1) - N (c + m_K)
  C is cheaper overall while T < T* = S(c) / (t_K - t_1)   (T* = 0 when S(c) <= 0: never cheaper)
T* is reported for every person cost of config cost_model.person_cost_minutes, with the interval
from the people equivalent interval of script 31 (train_test_paired where available: ridge and the
ShallowNet rerun with predictions, D070; otherwise train_paired) and the censoring flag of that interval. The break even person cost at T = 0,
c* = (N m_K - PE_C m_1) / (PE_C - N), is also reported and must equal script 25 for question b.

Minutes: training minutes from script 30 (ridge) and script 23 (ShallowNet); assessment minutes from
the recordings of the question b test people (script 30 keys and script 05 recordings): t_K is the
mean over test people of the summed minutes of the K tasks of each training set, averaged over
training sets. ShallowNet reuses the training sets and task draws of script 06, so its t_K is taken
from the same draws and the Tier 1 question b people of script 30.

Inputs : outputs/31_uncertainty/people_equivalent.tsv; outputs/30_ridge_predictions/ (fits, keys);
         outputs/23_deep_task_diversity/results.tsv; outputs/05_features_tasks_logpsd/recordings.tsv;
         outputs/25_cost_model/break_even.tsv (check only)
Outputs: outputs/32_deployment_cost/
  deployment.tsv     one row per (model, experiment, target, design, N, K, person cost)
  record_check.tsv   c* against script 25
  deployment.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\32_deployment_cost.py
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


def saving(pe, n, c, m_k, m_1):
    return pe * (c + m_1) - n * (c + m_k)


def t_star(s, t_k, t_1):
    return max(s, 0.0) / (t_k - t_1) if t_k > t_1 else np.inf


def c_star(n, pe, m_k, m_1):
    return max((n * m_k - pe * m_1) / (pe - n), 0.0) if pe > n else np.inf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    grid = [float(c) for c in cfg["cost_model"]["person_cost_minutes"]]
    fig_n = int(cfg["figures"]["cost_n"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    files = {"pe31": root / "31_uncertainty" / "people_equivalent.tsv",
             "fits30": root / "30_ridge_predictions" / "fits.tsv",
             "keys30": root / "30_ridge_predictions" / "keys_tier1.tsv",
             "r23": root / "23_deep_task_diversity" / "results.tsv",
             "rec05": root / "05_features_tasks_logpsd" / "recordings.tsv",
             "be25": root / "25_cost_model" / "break_even.tsv"}
    pe = pd.read_csv(files["pe31"], sep="\t")
    fits = pd.read_csv(files["fits30"], sep="\t")

    # Minutes per training person and per assessed person, by (model, experiment, design, n, k)
    fits = fits[fits["target"] == "age"]          # minutes do not depend on the target
    mins = (fits.assign(m=fits["train_minutes"] / fits["n"])
            .groupby(["experiment", "design", "n", "k"], as_index=False)
            .agg(m=("m", "mean"), t=("test_b_minutes_per_person", "mean")).assign(model="ridge_spectra"))
    if files["r23"].exists():
        r23 = pd.read_csv(files["r23"], sep="\t")
        r23 = r23[r23["target"] == r23["target"].iloc[0]].drop_duplicates(["n", "resample", "k"])
        keys = pd.read_csv(files["keys30"], sep="\t", dtype={"participant_id": str})
        rec = pd.read_csv(files["rec05"], sep="\t", dtype={"participant_id": str})
        test_b = keys.loc[keys["set"] == "b", "participant_id"].unique()
        per_task = rec[rec["participant_id"].isin(test_b)].groupby("task")["seconds"].sum() / 60 / len(test_b)
        r23 = r23.assign(m=r23["train_minutes"] / r23["n"],
                         t=[sum(per_task[t] for t in s.split(";")) for s in r23["tasks"]])
        mins = pd.concat([mins, r23.groupby(["n", "k"], as_index=False).agg(m=("m", "mean"), t=("t", "mean"))
                          .assign(model="shallownet", experiment="tier1", design="random")], ignore_index=True)
    mins = mins.set_index(["model", "experiment", "design", "n", "k"])
    # Models priced here and whose minutes they use: shallownet_predictions reruns the protocol of
    # record on the same training sets (D070), so it has the same minutes and the two level interval.
    # The matched variants change the data by design and are not priced.
    minutes_model = {"ridge_spectra": "ridge_spectra", "shallownet": "shallownet", "shallownet_predictions": "shallownet"}

    rows = []
    sel = pe[(pe["question"] == "b_C") & ~((pe["design"] == "random") & (pe["k"] == 1))
             & pe["model"].isin(list(minutes_model))]
    for r in sel.itertuples():
        mm = minutes_model[r.model]
        scheme = "train_test_paired" if pd.notna(getattr(r, "ci_low_train_test_paired", np.nan)) else "train_paired"
        lo, hi = getattr(r, f"ci_low_{scheme}"), getattr(r, f"ci_high_{scheme}")
        cens = bool(getattr(r, f"censored_{scheme}"))
        m_k, t_k = mins.loc[(mm, r.experiment, r.design, r.n, r.k), ["m", "t"]]
        m_1, t_1 = mins.loc[(mm, r.experiment, "random", r.n, 1), ["m", "t"]]
        ok = r.flag == "interpolated"
        for c in grid:
            s = saving(r.people_equivalent, r.n, c, m_k, m_1)
            ts = t_star(s, t_k, t_1) if ok else np.nan
            rows.append({"model": r.model, "experiment": r.experiment, "target": r.target, "design": r.design,
                         "n": r.n, "k": r.k, "person_cost_minutes": c, "minutes_per_training_person_k": m_k,
                         "minutes_per_training_person_1": m_1, "minutes_per_assessed_person_k": t_k,
                         "minutes_per_assessed_person_1": t_1, "people_equivalent": r.people_equivalent,
                         "pe_ci_low": lo, "pe_ci_high": hi, "pe_flag": r.flag, "pe_interval_scheme": scheme,
                         "pe_interval_censored": cens, "training_saving_minutes": s if ok else np.nan,
                         "break_even_assessed_people": ts,
                         "break_even_assessed_people_ci_low": t_star(saving(lo, r.n, c, m_k, m_1), t_k, t_1) if ok else np.nan,
                         "break_even_assessed_people_ci_high": t_star(saving(hi, r.n, c, m_k, m_1), t_k, t_1) if ok else np.nan,
                         "break_even_assessed_per_training_person": ts / r.n if ok else np.nan,
                         "break_even_person_cost_at_t0": c_star(r.n, r.people_equivalent, m_k, m_1) if ok else np.nan})
    dep = pd.DataFrame(rows)
    dep.to_csv(out / "deployment.tsv", sep="\t", index=False, lineterminator="\n")

    checks = []
    if files["be25"].exists():
        be = pd.read_csv(files["be25"], sep="\t")
        be = be[(be["question"] == "b") & (be["alignment"].isin(["indicator", "none"]))]
        mine = dep[(dep["experiment"] == "tier1") & (dep["design"] == "random")].drop_duplicates(["model", "target", "n", "k"])
        j = mine.merge(be[["model", "target", "n", "k", "break_even_person_cost"]], on=["model", "target", "n", "k"])
        for model, jm in j.groupby("model"):
            both = jm[np.isfinite(jm["break_even_person_cost"]) & np.isfinite(jm["break_even_person_cost_at_t0"])]
            checks.append({"check": f"{model}: c* at T = 0 against script 25, question b", "n_compared": len(jm),
                           "n_finite": len(both),
                           "max_abs_diff": float(np.abs(both["break_even_person_cost"] - both["break_even_person_cost_at_t0"]).max())
                           if len(both) else np.nan,
                           "infinite_agree": bool((np.isinf(jm["break_even_person_cost"])
                                                   == np.isinf(jm["break_even_person_cost_at_t0"])).all())})
    chk = pd.DataFrame(checks)
    chk.to_csv(out / "record_check.tsv", sep="\t", index=False, lineterminator="\n")
    if len(chk):
        print(chk.to_string(index=False))

    panels = dep[["model", "experiment", "target"]].drop_duplicates().to_records(index=False)
    fig, ax = plt.subplots(1, max(len(panels), 1), figsize=(3.6 * max(len(panels), 1), 3.6), squeeze=False)
    for axi, (model, exp, target) in zip(ax[0], panels):
        d = dep[(dep["model"] == model) & (dep["experiment"] == exp) & (dep["target"] == target)
                & (dep["n"] == fig_n) & (dep["design"] == "random")]
        for k, s in d.groupby("k"):
            y = s["break_even_assessed_per_training_person"].replace(np.inf, np.nan)
            axi.plot(s["person_cost_minutes"], y, "o-", ms=3, label=f"K = {k}")
        axi.set_xscale("symlog", linthresh=10)
        axi.set_xlabel("Cost of one training person (minutes)")
        axi.set_ylabel("Break even: assessed people per training person")
        axi.set_title(f"{model}, {exp}, {target}, N = {fig_n}", fontsize=8)
        if axi.get_legend_handles_labels()[0]:
            axi.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"deployment.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={f"{k}_sha256": sha256_file(f) for k, f in files.items() if f.exists()},
                   extra={"person_cost_minutes": grid})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

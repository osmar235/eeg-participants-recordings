r"""34_budget_control.py

Separates what extra recordings add from what extra training updates add for ShallowNet (decision
D073). No model fitting: it combines the predictions of two script 23 variants on the same training
people and the same test people.
  with_predictions  the protocol of record: K recordings per person, 35 epochs over them
  rest_long         resting state only, trained for exactly the updates of the K arm of record

Two comparisons per K > 1, each with the three bootstrap schemes and censoring rule of script 31
(D067; its functions are reused, so the statistics are identical):
  recordings_at_equal_updates   design: K recordings (record); reference curve: resting state with
                                the same updates (rest_long at that K). The value of the recordings
                                themselves, with optimization held equal.
  longer_training_of_rest       design: resting state with the updates of the K arm (rest_long);
                                reference curve: resting state with 35 epochs (record, K = 1). What
                                the extra updates alone are worth.
Reported for question a and for question b protocol B (test people give resting state); protocol C
is reported for the first comparison only (the rest_long networks never saw the other tasks).

Inputs : outputs/23_deep_task_diversity/with_predictions/ and outputs/23_deep_task_diversity/rest_long/
         (fits.tsv, keys_tier1.tsv, predictions_tier1.npz); scripts/31_uncertainty.py (functions)
Outputs: outputs/34_budget_control/
  people_equivalent.tsv, contrasts.tsv, study_spread.tsv   as script 31, with columns comparison and budget_k
  budget_control.png/.pdf
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\34_budget_control.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402

spec = importlib.util.spec_from_file_location("u31", Path(__file__).resolve().parent / "31_uncertainty.py")
u31 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u31)


def load(folder):
    fits = pd.read_csv(folder / "fits.tsv", sep="\t")
    keys = pd.read_csv(folder / "keys_tier1.tsv", sep="\t", dtype={"participant_id": str})
    with np.load(folder / "predictions_tier1.npz") as z:
        P = z["P"]
    return fits, keys, P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--bootstrap", type=int, default=None, help="sandbox only: fewer replicates")
    args = ap.parse_args()
    cfg = load_config()
    uc, bc = cfg["uncertainty"], cfg["budget_control"]
    n_boot = int(uc["bootstrap"]) if args.bootstrap is None else args.bootstrap
    if args.bootstrap is not None and Path(args.out_root).parts[0] == "outputs":
        raise RuntimeError("--bootstrap is for sandbox runs only.")
    censor = float(uc["censor_share"])
    tasks = list(cfg["task_diversity"]["tiers"]["tier1"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    d_rec, d_rl = root / bc["record_source"], root / bc["rest_long_source"]
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg["seed"]), 34]))

    f_rec, k_rec, P_rec = load(d_rec)
    f_rl, k_rl, P_rl = load(d_rl)
    if not k_rec[["set", "participant_id", "task"]].equals(k_rl[["set", "participant_id", "task"]]):
        raise RuntimeError("The two variants have different test layouts.")
    P = np.vstack([P_rec, P_rl])
    f_rl = f_rl.assign(row=f_rl["row"] + len(P_rec))
    keys = k_rec
    for f in (f_rec, f_rl):
        if f.groupby(["target", "n", "resample", "k"]).size().max() > 1:
            raise RuntimeError("More than one random start per training set; not supported.")

    PE, CT, SP = [], [], []
    for target in sorted(f_rl["target"].unique()):
        rec_t, rl_t = f_rec[f_rec["target"] == target], f_rl[f_rl["target"] == target]
        for K in sorted(rl_t["k"].unique()):
            plans = [("recordings_at_equal_updates", rl_t[rl_t["k"] == K].assign(k=1), rec_t[rec_t["k"] == K]),
                     ("longer_training_of_rest", rec_t[rec_t["k"] == 1], rl_t[rl_t["k"] == K])]
            for name, ref, des in plans:
                common = set(ref["resample"]) & set(des["resample"])
                ref, des = ref[ref["resample"].isin(common)], des[des["resample"].isin(common)]
                # common N grid and resamples on both sides
                ns = sorted(set(ref["n"]) & set(des["n"]))
                ft = pd.concat([ref, des])
                ft = ft[ft["n"].isin(ns)].assign(design="random").reset_index(drop=True)
                ft["resample"] = ft["resample"].map({r: i for i, r in enumerate(sorted(common))})
                R = len(common)
                src = u31.RidgeSource(P, ft, keys, target, tasks)
                pe, ct, sp = u31.analyse(name, "tier1", target, ft, src.metrics(), src, R, n_boot, rng, censor)
                for rows in (pe, ct, sp):
                    for r in rows:
                        r["comparison"], r["budget_k"] = name, int(K)
                PE += [r for r in pe if not (name == "longer_training_of_rest" and r["question"] in ("b_C", "b_Cmatched"))]
                CT += [r for r in ct if not (name == "longer_training_of_rest" and r["contrast"] not in ("a_k_vs_rest", "b_B_minus_A"))]
                SP += sp
                print(f"{target} K = {K} {name}: {len(ft)} fits, {R} resamples, N {ns}")

    PE, CT, SP = pd.DataFrame(PE), pd.DataFrame(CT), pd.DataFrame(SP)
    for df in (PE, CT, SP):
        df.drop(columns=["model"], inplace=True)
    PE = PE[~((PE["k"] == 1))]                       # the reference cells themselves
    PE.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")
    CT.to_csv(out / "contrasts.tsv", sep="\t", index=False, lineterminator="\n")
    SP.to_csv(out / "study_spread.tsv", sep="\t", index=False, lineterminator="\n")

    targets = sorted(PE["target"].unique())
    fig, ax = plt.subplots(2, len(targets), figsize=(5 * len(targets), 7.5), squeeze=False)
    for j, target in enumerate(targets):
        for i, name in enumerate(("recordings_at_equal_updates", "longer_training_of_rest")):
            d = PE[(PE["target"] == target) & (PE["comparison"] == name) & (PE["question"] == "a")]
            for K, s in d.groupby("budget_k"):
                s = s.sort_values("n")
                y = s["people_equivalent_per_person"]
                lo, hi = s["ci_low_train_test_paired"] / s["n"], s["ci_high_train_test_paired"] / s["n"]
                ax[i, j].errorbar(s["n"] * (1 + 0.05 * (K - 3)), y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                                  fmt="o-", ms=3, capsize=2, label=f"budget of K = {K}")
            ax[i, j].axhline(1, color="grey", ls=":")
            ax[i, j].set_xscale("log"); ax[i, j].set_xlabel("Training people (N)")
            ax[i, j].set_ylabel("People equivalent per person")
            ax[i, j].set_title(f"ShallowNet, {target}, question a: {name.replace('_', ' ')}", fontsize=8)
            ax[i, j].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"budget_control.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root,
                   inputs={"record_fits_sha256": sha256_file(d_rec / "fits.tsv"),
                           "record_predictions_sha256": sha256_file(d_rec / "predictions_tier1.npz"),
                           "rest_long_fits_sha256": sha256_file(d_rl / "fits.tsv"),
                           "rest_long_predictions_sha256": sha256_file(d_rl / "predictions_tier1.npz"),
                           "script31_sha256": sha256_file(Path(__file__).resolve().parent / "31_uncertainty.py")},
                   extra={"bootstrap": n_boot, "censor_share": censor})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

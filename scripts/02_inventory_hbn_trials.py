r"""02_inventory_hbn_trials.py

Per recording inventory of HBN-EEG from metadata only (no EEG signals needed). Answers the
Paper 2 feasibility questions and informs the Paper 1 task choice and download plan:
  * trial markers per participant per task (definitions in config, decision D015)
  * recording duration, sampling rate, and channel count per recording (from *_eeg.json)
  * size of each original 500 Hz recording file (from the git-annex key; nothing downloaded)
  * how many participants have at least k trial markers per task
  * how many participants have each pair of tasks available

Counting only. Valid trial rules and exclusions are later decisions.

Inputs : outputs/01_inventory_hbn_metadata/participants_all.tsv and event_value_counts.tsv
         <data root>/raw/hbn_metadata/<accession>/sub-*/eeg/*_eeg.json and *_eeg.set
Outputs: outputs/02_inventory_hbn_trials/
  recordings.tsv           one row per recording (participant, task, run)
  participant_task.tsv     one row per participant and task (runs summed)
  task_summary.tsv         per task: participants, availability, trials, duration, size
  trial_thresholds.tsv     per task: participants with at least k trial markers
  task_coavailability.tsv  participants with both tasks flagged available
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\02_inventory_hbn_trials.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import (REPO_ROOT, data_path, load_config, output_dir, sha256_file,  # noqa: E402
                                 sha256_files, write_manifest)

FNAME = re.compile(r"(sub-[^_]+)_task-([^_]+)(?:_run-(\d+))?_eeg\.json$")
ANNEX_SIZE = re.compile(r"SHA256E-s(\d+)--")
NON_TASK_COLS = {"release", "accession", "participant_id", "release_number", "sex", "age", "ehq_total",
                 "commercial_use", "full_pheno", "p_factor", "attention", "internalizing", "externalizing"}


def annex_bytes(path: Path) -> float:
    """File size encoded in the git-annex key. Works for symlinks (Linux) and pointer files (Windows)."""
    try:
        target = str(path.readlink()) if path.is_symlink() else path.read_text(errors="ignore")[:1000]
    except OSError:
        return float("nan")
    m = ANNEX_SIZE.search(target)
    return float(m.group(1)) if m else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where script 01 outputs are read from")
    args = ap.parse_args()

    cfg = load_config()
    meta_root = data_path(cfg, "hbn_metadata")
    in01 = REPO_ROOT / args.in_root / "01_inventory_hbn_metadata"
    out = output_dir(__file__, args.out_root)
    markers = cfg["inventory"]["trial_markers"]
    grid = cfg["inventory"]["min_trials_grid"]

    parts = pd.read_csv(in01 / "participants_all.tsv", sep="\t", dtype=str, keep_default_na=False)
    values = pd.read_csv(in01 / "event_value_counts.tsv", sep="\t", dtype={"run": str}, keep_default_na=False)

    # Trial markers per recording
    values["is_marker"] = [bool(re.match(markers[t], v)) if t in markers else False
                           for t, v in zip(values["task"], values["value"])]
    trials = (values[values["is_marker"]].groupby(["participant_id", "task", "run"])["n"].sum()
              .rename("n_trial_markers"))

    # Recording sidecars and file sizes
    rows, json_files = [], []
    for release, acc in cfg["hbn"]["releases"].items():
        for jf in sorted((meta_root / acc).glob("sub-*/eeg/*_eeg.json")):
            m = FNAME.search(jf.name)
            if not m:
                continue
            json_files.append(jf)
            meta = json.loads(jf.read_text(encoding="utf-8"))
            sub, task, run = m.group(1), m.group(2), m.group(3) or ""
            set_file = jf.with_name(jf.name.replace("_eeg.json", "_eeg.set"))
            rows.append({"release": release, "participant_id": sub, "task": task, "run": run,
                         "duration_s": meta.get("RecordingDuration"), "sfreq": meta.get("SamplingFrequency"),
                         "n_channels": meta.get("EEGChannelCount"),
                         "bytes_500hz": annex_bytes(set_file) if (set_file.is_symlink() or set_file.exists()) else float("nan")})
    rec = pd.DataFrame(rows).merge(trials.reset_index(), on=["participant_id", "task", "run"], how="left")
    rec["n_trial_markers"] = rec["n_trial_markers"].fillna(0).astype("Int64")
    rec["n_trial_markers"] = rec["n_trial_markers"].where(rec["task"].isin(list(markers.keys())))
    rec.to_csv(out / "recordings.tsv", sep="\t", lineterminator="\n", index=False)

    # Participant by task (runs summed); task names in participants.tsv carry run suffixes
    pt = (rec.groupby(["release", "participant_id", "task"])
          .agg(n_runs=("run", "size"), duration_s=("duration_s", "sum"),
               n_trial_markers=("n_trial_markers", lambda x: x.sum(min_count=1)),
               bytes_500hz=("bytes_500hz", lambda b: b.sum(min_count=1))).reset_index())
    task_cols = [c for c in parts.columns if c not in NON_TASK_COLS]
    flags = parts.melt(id_vars=["participant_id"], value_vars=task_cols, var_name="task_run", value_name="flag")
    flags["task"] = flags["task_run"].str.replace(r"_\d+$", "", regex=True)
    rank = {"available": 0, "caution": 1, "unavailable": 2}
    flags["r"] = flags["flag"].map(rank).fillna(3)
    worst = flags.groupby(["participant_id", "task"])["r"].max().map({v: k for k, v in rank.items()}).rename("worst_run_flag")
    pt = pt.merge(worst.reset_index(), on=["participant_id", "task"], how="left")
    pt.to_csv(out / "participant_task.tsv", sep="\t", lineterminator="\n", index=False)

    # Task summary
    def q(x, p):
        return x.quantile(p) if x.notna().any() else pd.NA
    summ = pt.groupby("task").agg(
        participants_with_recording=("participant_id", "nunique"),
        all_runs_available=("worst_run_flag", lambda f: int((f == "available").sum())),
        trials_median=("n_trial_markers", lambda x: q(x, .5)),
        trials_p10=("n_trial_markers", lambda x: q(x, .1)),
        trials_p90=("n_trial_markers", lambda x: q(x, .9)),
        duration_s_median=("duration_s", "median"),
        size_gb_500hz_total=("bytes_500hz", lambda b: round(b.sum() / 1e9, 1)),
    )
    summ.to_csv(out / "task_summary.tsv", sep="\t", lineterminator="\n")

    # Participants with at least k trial markers (all runs flagged available)
    ok = pt[(pt["worst_run_flag"] == "available") & pt["n_trial_markers"].notna()]
    thr = pd.DataFrame({f"ge_{k}": ok.groupby("task")["n_trial_markers"].apply(lambda x, k=k: int((x >= k).sum()))
                        for k in grid})
    thr.to_csv(out / "trial_thresholds.tsv", sep="\t", lineterminator="\n")

    # Co-availability (all runs of both tasks flagged available)
    avail = pt[pt["worst_run_flag"] == "available"].assign(v=1).pivot_table(
        index="participant_id", columns="task", values="v", fill_value=0)
    (avail.T @ avail).astype(int).to_csv(out / "task_coavailability.tsv", sep="\t", lineterminator="\n")

    write_manifest(out, __file__, args.out_root,
                   inputs={"participants_all_sha256": sha256_file(in01 / "participants_all.tsv"),
                           "event_value_counts_sha256": sha256_file(in01 / "event_value_counts.tsv"),
                           "eeg_json_sha256": sha256_files(json_files),
                           "n_eeg_json": len(json_files)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

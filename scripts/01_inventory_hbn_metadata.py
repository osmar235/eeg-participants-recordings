r"""01_inventory_hbn_metadata.py

Descriptive inventory of HBN-EEG metadata (no EEG signals needed). Supports:
  * Paper 1 Step 2: how many participants have each task, with which demographics and targets.
  * Paper 2 feasibility: events per participant per task and run, and task overlap per participant.

This script only counts. It does not define valid trials or apply exclusions; those are later
decisions to be logged in DECISIONS.md.

Inputs : <data root>/raw/hbn_metadata/<accession>/ (from scripts/00a_download_hbn_metadata.ps1)
Outputs: outputs/01_inventory_hbn_metadata/
  participants_all.tsv        participants.tsv of all releases stacked
  task_availability.tsv       participants per task by availability flag (available/caution/unavailable)
  tasks_per_participant.tsv   distribution of the number of available tasks per participant
  events_files.tsv            one row per events.tsv file: participant, task, run, rows
  event_value_counts.tsv      long table: participant, task, run, event value, count
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\01_inventory_hbn_metadata.py
Assistant smoke tests:    python scripts/01_inventory_hbn_metadata.py --out-root sandbox
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import data_path, load_config, output_dir, sha256_files, write_manifest  # noqa: E402

FNAME = re.compile(r"(sub-[^_]+)_task-([^_]+)(?:_run-(\d+))?_events\.tsv$")
NON_TASK_COLS = {"participant_id", "release_number", "sex", "age", "ehq_total", "commercial_use",
                 "full_pheno", "p_factor", "attention", "internalizing", "externalizing"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    meta_root = data_path(cfg, "hbn_metadata")
    out = output_dir(__file__, args.out_root)

    part_files, event_files = [], []
    participants, files_rows, value_rows = [], [], []

    for release, acc in cfg["hbn"]["releases"].items():
        ds = meta_root / acc
        if not ds.exists():
            raise FileNotFoundError(f"{ds} missing; run scripts/00a_download_hbn_metadata.ps1")
        pfile = ds / "participants.tsv"
        part_files.append(pfile)
        p = pd.read_csv(pfile, sep="\t", dtype=str, keep_default_na=False)
        p.insert(0, "accession", acc)
        p.insert(0, "release", release)
        participants.append(p)

        for ef in sorted(ds.glob("sub-*/eeg/*_events.tsv")):
            m = FNAME.search(ef.name)
            if not m:
                continue
            event_files.append(ef)
            sub, task, run = m.group(1), m.group(2), m.group(3) or ""
            ev = pd.read_csv(ef, sep="\t", dtype=str, keep_default_na=False)
            files_rows.append({"release": release, "participant_id": sub, "task": task, "run": run,
                               "n_rows": len(ev), "file": ef.relative_to(ds).as_posix()})
            if "value" in ev.columns:
                vc = ev["value"].value_counts()
                for val, n in vc.items():
                    value_rows.append({"release": release, "participant_id": sub, "task": task,
                                       "run": run, "value": val, "n": int(n)})

    parts = pd.concat(participants, ignore_index=True)
    parts.to_csv(out / "participants_all.tsv", sep="\t", lineterminator="\n", index=False)

    task_cols = [c for c in parts.columns if c not in NON_TASK_COLS | {"release", "accession"}]
    avail = (parts[task_cols].melt(var_name="task", value_name="flag")
             .value_counts().rename("n_participants").reset_index()
             .pivot(index="task", columns="flag", values="n_participants").fillna(0).astype(int))
    avail.to_csv(out / "task_availability.tsv", sep="\t", lineterminator="\n")

    n_avail = (parts[task_cols] == "available").sum(axis=1)
    n_avail.value_counts().sort_index().rename_axis("n_tasks_available").rename("n_participants") \
        .to_csv(out / "tasks_per_participant.tsv", sep="\t", lineterminator="\n")

    pd.DataFrame(files_rows).to_csv(out / "events_files.tsv", sep="\t", lineterminator="\n", index=False)
    pd.DataFrame(value_rows).to_csv(out / "event_value_counts.tsv", sep="\t", lineterminator="\n", index=False)

    write_manifest(out, __file__, args.out_root,
                   inputs={"participants_tsv_sha256": sha256_files(part_files),
                           "events_tsv_sha256": sha256_files(event_files),
                           "n_participants_files": len(part_files),
                           "n_events_files": len(event_files)})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

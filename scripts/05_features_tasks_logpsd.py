r"""05_features_tasks_logpsd.py

Shared feature space for the task diversity experiment (decisions D032 to D034): one log PSD
vector (channel by frequency) per recording, for resting state and the tasks of the selected tier,
computed the same way for every task. Also writes the joint task availability of record.

Task periods: resting state = the eyes open and eyes closed segments of script 03, pooled;
movies = from video_start to video_stop. Same Welch settings, reference and frequency range as
script 03 (config section features_rest). Every excluded recording is listed with the reason.

Inputs : outputs/01_inventory_hbn_metadata/participants_all.tsv
         outputs/04_learning_curves_ridge/test_set.tsv
         <data root>/raw/hbn_l100/R*_L100_bdf/sub-*/eeg/*task-<task>_eeg.bdf and _events.tsv
Outputs: outputs/05_features_tasks_logpsd/
  joint_availability.tsv   participants with every task of nested task sets flagged available
  recordings.tsv           one row per included recording: participant, task, seconds, row index
  exclusions.tsv           excluded recordings and reason
  task_pool.tsv            one row per participant: age, sex, release, test set membership,
                           tasks included, whether all tier tasks are included
  feature_index.tsv        column index: channel, frequency
  run_manifest.json        includes the SHA256 of the feature file
         <data root>/derived/05_features_tasks_logpsd.npz (hash in manifest)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\05_features_tasks_logpsd.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.features import log_psd, movie_segment, read_events, rest_segments  # noqa: E402
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def all_runs_available(parts: pd.DataFrame, task: str) -> pd.Series:
    cols = [c for c in parts.columns if c == task or c.startswith(task + "_")]
    return (parts[cols] == "available").all(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where outputs of scripts 01 and 04 are read from")
    ap.add_argument("--limit", type=int, default=None, help="first N participants only (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    fc, td = cfg["features_rest"], cfg["task_diversity"]
    tasks = td["tiers"][td["tier"]]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    derived = data_root() / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    suffix = "" if Path(args.out_root).parts[0] == "outputs" else "_sandbox"
    feat_file = derived / f"05_features_tasks_logpsd_{td['tier']}{suffix}.npz"

    in_root = REPO_ROOT / args.in_root
    parts_file = in_root / "01_inventory_hbn_metadata" / "participants_all.tsv"
    test_file = in_root / "04_learning_curves_ridge" / "test_set.tsv"
    parts = pd.read_csv(parts_file, sep="\t", dtype=str, keep_default_na=False)
    test_ids = set(pd.read_csv(test_file, sep="\t", dtype=str)["participant_id"])

    # Joint availability of record for nested task sets
    m = pd.Series(True, index=parts.index)
    rows = []
    for t in td["availability_order"]:
        m &= all_runs_available(parts, t)
        rows.append({"add_task": t, "participants_all_available": int(m.sum())})
    pd.DataFrame(rows).to_csv(out / "joint_availability.tsv", sep="\t", index=False, lineterminator="\n")

    if args.limit:
        parts = parts.iloc[: args.limit]
    avail = {t: all_runs_available(parts, t) for t in tasks}

    feats, recs, excl = [], [], []
    ref_channels, freqs_ref = None, None
    for k, p in enumerate(parts.itertuples(index=False)):
        pid, rel = p.participant_id, p.release
        for t in tasks:
            if not avail[t].iloc[k]:
                continue
            eeg_dir = l100 / f"{rel}_L100_bdf" / pid / "eeg"
            bdf, evf = eeg_dir / f"{pid}_task-{t}_eeg.bdf", eeg_dir / f"{pid}_task-{t}_events.tsv"
            if not (bdf.exists() and evf.exists()):
                excl.append((pid, rel, t, "BDF or events file missing")); continue
            try:
                raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
            except Exception as e:  # noqa: BLE001
                excl.append((pid, rel, t, f"BDF unreadable: {type(e).__name__}")); continue
            raw.pick("eeg")
            if ref_channels is None:
                ref_channels = list(raw.ch_names)
            if list(raw.ch_names) != ref_channels:
                excl.append((pid, rel, t, "channel set differs from first recording")); continue
            if fc["reference"] == "average":
                raw.set_eeg_reference("average", projection=False, verbose=False)
            data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
            t_end = data.shape[1] / sfreq
            ev = read_events(evf)
            if t == "RestingState":
                segs, min_s = rest_segments(ev, fc["conditions"], fc["skip_after_instruction_s"], t_end), \
                    td["min_seconds"]["RestingState"]
            else:
                segs, min_s = movie_segment(ev, td["movie_start"], td["movie_stop"], t_end), \
                    td["min_seconds"]["movie"]
            secs = round(sum(b - a for a, b in segs), 2)
            if secs < min_s:
                excl.append((pid, rel, t, f"{secs} s below minimum")); continue
            vec, freqs = log_psd(data, sfreq, segs, fc)
            if vec is None:
                excl.append((pid, rel, t, "no complete Welch window")); continue
            freqs_ref = freqs if freqs_ref is None else freqs_ref
            feats.append(vec.ravel())
            recs.append({"row": len(feats) - 1, "participant_id": pid, "release": rel, "task": t,
                         "seconds": secs})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} participants processed, {len(recs)} recordings included")

    X = np.vstack(feats)
    rec = pd.DataFrame(recs)
    np.savez_compressed(feat_file, X=X, participant_id=rec["participant_id"].to_numpy(dtype=str),
                        task=rec["task"].to_numpy(dtype=str))
    rec.to_csv(out / "recordings.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "release", "task", "reason"]).to_csv(
        out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame([(ch, f) for ch in ref_channels for f in freqs_ref], columns=["channel", "freq_hz"]).to_csv(
        out / "feature_index.tsv", sep="\t", index=True, index_label="column", lineterminator="\n")

    have = rec.groupby("participant_id")["task"].apply(set)
    pool = parts[["participant_id", "release", "age", "sex"]].copy()
    pool["in_test_set"] = pool["participant_id"].isin(test_ids)
    pool["tasks_included"] = pool["participant_id"].map(lambda i: ";".join(sorted(have.get(i, set()))))
    pool["n_tasks_included"] = pool["participant_id"].map(lambda i: len(have.get(i, set())))
    pool["all_tier_tasks"] = pool["n_tasks_included"] == len(tasks)
    pool.to_csv(out / "task_pool.tsv", sep="\t", index=False, lineterminator="\n")

    write_manifest(out, __file__, args.out_root,
                   inputs={"participants_all_sha256": sha256_file(parts_file),
                           "test_set_sha256": sha256_file(test_file)},
                   extra={"tier": td["tier"], "tasks": tasks,
                          "feature_file": feat_file.relative_to(data_root()).as_posix(),
                          "feature_file_sha256": sha256_file(feat_file),
                          "n_recordings": len(rec), "n_excluded": len(excl), "n_features": int(X.shape[1]),
                          "n_training_pool_all_tasks": int((pool["all_tier_tasks"] & ~pool["in_test_set"]).sum()),
                          "n_test_with_rest": int(pool.loc[pool["in_test_set"], "tasks_included"]
                                                  .str.contains("RestingState").sum())})
    print(f"Wrote {out}: {len(rec)} recordings, {len(excl)} excluded")


if __name__ == "__main__":
    main()

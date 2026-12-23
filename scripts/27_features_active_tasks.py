r"""27_features_active_tasks.py

Features of the two active Tier 2 tasks (decisions D032, D061), in exactly the feature space of
script 05: average reference over all channels, log10 of the median Welch PSD over every 2 s window
of the task period, per channel, 1 to 40 Hz (config features_rest), same channel order as script 05.

Task period (D061, config tier2.active_tasks): one segment per block, from the block start marker
to the last task event of the block plus a short pad; a block ends early at the first event of
another task (some recordings run on into the next task). A person's runs of a task are pooled
into one recording (all Welch windows of all runs), so every task gives one feature vector per
person, as resting state and the movies do in script 05. People and runs: those flagged available
for every run of the task in the inventory (script 01).
Guards (D064): the run refuses to start unless the checksum file of the Tier 2 download lists files
(it is written only when the download has finished), and it stops without writing outputs when more
than config tier2.max_missing_share of the recordings flagged available have runs missing on disk.

Inputs : data/checksums/hbn_l100_tier2_sha256.tsv (download of record);
         outputs/01_inventory_hbn_metadata/participants_all.tsv; outputs/05_features_tasks_logpsd/
         (feature_index.tsv, manifest); <data root>/raw/hbn_l100/.../*task-<task>_run-<r>_eeg.bdf, _events.tsv
Outputs: outputs/27_features_active_tasks/
  recordings.tsv   one row per included recording: participant, task, runs, seconds, row index
  exclusions.tsv   excluded recordings and reason
  run_manifest.json (SHA256 of the feature file)
         <data root>/derived/27_features_active_tasks.npz

Usage (repository root):  .\.venv\Scripts\python.exe scripts\27_features_active_tasks.py
Runtime: roughly as script 05 for two tasks (about 6,000 runs).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.features import block_segments, log_psd, read_events  # noqa: E402
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--limit", type=int, default=None, help="first N participants only (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    fc, t2 = cfg["features_rest"], cfg["tier2"]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    of_record = Path(args.out_root).parts[0] == "outputs"
    feat_file = (data_root() / "derived" / "27_features_active_tasks.npz") if of_record \
        else out / "27_features_active_tasks_sandbox.npz"
    feat_file.parent.mkdir(parents=True, exist_ok=True)
    root = REPO_ROOT / args.in_root
    sums = REPO_ROOT / cfg["paths"]["checksums"] / "hbn_l100_tier2_sha256.tsv"
    if of_record and (not sums.exists() or len(pd.read_csv(sums, sep="\t")) == 0):
        raise RuntimeError(f"{sums.name} lists no files: the Tier 2 download has not finished (D064).")
    parts_file = root / "01_inventory_hbn_metadata" / "participants_all.tsv"
    parts = pd.read_csv(parts_file, sep="\t", dtype=str, keep_default_na=False)
    fidx05 = pd.read_csv(root / "05_features_tasks_logpsd" / "feature_index.tsv", sep="\t")
    channels05 = list(dict.fromkeys(fidx05["channel"]))
    freqs05 = np.array(sorted(set(fidx05["freq_hz"])))
    if args.limit:
        parts = parts.iloc[: args.limit]

    feats, recs, excl = [], [], []
    for k, p in enumerate(parts.itertuples(index=False)):
        pid, rel = p.participant_id, p.release
        for task, tc in t2["active_tasks"].items():
            run_cols = sorted(c for c in parts.columns if c == task or c.startswith(task + "_"))
            if not run_cols or any(getattr(p, c) != "available" for c in run_cols):
                continue
            eeg_dir = l100 / f"{rel}_L100_bdf" / pid / "eeg"
            bdfs = sorted(eeg_dir.glob(f"{pid}_task-{task}_run-*_eeg.bdf"))
            if len(bdfs) != len(run_cols):
                excl.append((pid, rel, task, f"{len(bdfs)} of {len(run_cols)} runs on disk")); continue
            datas, segs, offset, secs, reason, sfreq = [], [], 0.0, 0.0, None, None
            for bdf in bdfs:
                evf = bdf.with_name(bdf.name.replace("_eeg.bdf", "_events.tsv"))
                try:
                    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
                except Exception as e:  # noqa: BLE001
                    reason = f"{bdf.name} unreadable: {type(e).__name__}"; break
                raw.pick("eeg")
                if list(raw.ch_names) != channels05:
                    reason = f"{bdf.name}: channel set differs from script 05"; break
                if fc["reference"] == "average":
                    raw.set_eeg_reference("average", projection=False, verbose=False)
                data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
                t_end = data.shape[1] / sfreq
                run_segs = block_segments(read_events(evf), tc["block_start"], tc["own_events"], tc["end_pad_s"],
                                          t2["neutral_events"], t_end)
                segs += [(a + offset, b + offset) for a, b in run_segs]
                secs += sum(b - a for a, b in run_segs)
                datas.append(data)
                offset += t_end
            if reason:
                excl.append((pid, rel, task, reason)); continue
            if secs < t2["min_seconds"]:
                excl.append((pid, rel, task, f"{round(secs, 2)} s below minimum")); continue
            vec, freqs = log_psd(np.concatenate(datas, axis=1), sfreq, segs, fc)
            if vec is None:
                excl.append((pid, rel, task, "no complete Welch window")); continue
            if not np.allclose(freqs, freqs05):
                raise RuntimeError("Frequency grid differs from script 05.")
            feats.append(vec.ravel())
            recs.append({"row": len(feats) - 1, "participant_id": pid, "release": rel, "task": task,
                         "n_runs": len(bdfs), "seconds": round(secs, 2)})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} participants processed, {len(recs)} recordings included")

    n_missing = sum(1 for e in excl if "runs on disk" in e[3])
    if n_missing > float(t2["max_missing_share"]) * (len(recs) + len(excl)):
        raise RuntimeError(f"{n_missing} of {len(recs) + len(excl)} recordings have runs missing on disk; "
                           "finish the download first (D064). No outputs written.")
    rec = pd.DataFrame(recs)
    np.savez_compressed(feat_file, X=np.vstack(feats), participant_id=rec["participant_id"].to_numpy(dtype=str),
                        task=rec["task"].to_numpy(dtype=str))
    rec.to_csv(out / "recordings.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "release", "task", "reason"]).to_csv(
        out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")
    loc = ({"feature_file": feat_file.relative_to(data_root()).as_posix()} if of_record
           else {"feature_file_repo": feat_file.relative_to(REPO_ROOT).as_posix()})
    write_manifest(out, __file__, args.out_root,
                   inputs={"participants_all_sha256": sha256_file(parts_file),
                           "checksums_tier2_sha256": sha256_file(sums) if sums.exists() else None,
                           "feature_index05_sha256": sha256_file(root / "05_features_tasks_logpsd" / "feature_index.tsv")},
                   extra={**loc, "feature_file_sha256": sha256_file(feat_file), "tasks": list(t2["active_tasks"]),
                          "n_recordings": len(rec), "n_excluded": len(excl), "n_features": int(len(feats[0]))})
    print(f"Wrote {out}: {len(rec)} recordings, {len(excl)} excluded")


if __name__ == "__main__":
    main()

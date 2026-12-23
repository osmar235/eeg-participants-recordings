r"""22_windows_tasks.py

Window cache for the deep network version of the task diversity experiment (decisions D055, D056).
For every recording of script 05 that belongs to a person of the training pool (every Tier 1 task,
outside the test set) or of the fixed test set: average reference over all channels, the 19
channel subset (config covariance), the task period of script 05 (resting state: the eyes open and
eyes closed segments; movies: video_start to video_stop), cut into non overlapping windows of
config deep.window_s seconds, divided by config deep.scale_uv and clipped to plus or minus config
deep.clip. Same rules as the resting state cache of script 18 (D048), applied to every task.

Resting state windows are cut again here (not taken from script 18) so that every recording in this
experiment follows the inclusion rules of script 05; one training pool person included by script 05
has no resting state windows in script 18.

Runs in the main environment (.venv). The cache is written sequentially as raw float16 (rows x
channels x samples), so memory use stays at one recording at a time.

Inputs : outputs/05_features_tasks_logpsd/ (recordings.tsv, task_pool.tsv, manifest)
         <data root>/raw/hbn_l100/.../*task-<task>_eeg.bdf and _events.tsv
Outputs: outputs/22_windows_tasks/
  windows_index.tsv      row, participant, task, window number
  recordings.tsv         per cached recording: windows and recording seconds (from script 05)
  exclusions.tsv         recordings that could not be cached, with the reason
  run_manifest.json      includes the SHA256 and shape of the cache
         <data root>/derived/22_windows_tasks.f16 (sandbox runs: inside the sandbox output folder)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\22_windows_tasks.py
Runtime: roughly one hour (about 11,000 recordings); cache about 7 to 8 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.features import movie_segment, read_events, rest_segments  # noqa: E402
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()

    cfg = load_config()
    fc, td, cv, dp = cfg["features_rest"], cfg["task_diversity"], cfg["covariance"], cfg["deep"]
    tasks = td["tiers"][td["tier"]]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    of_record = Path(args.out_root).parts[0] == "outputs"
    if of_record:
        cache = data_root() / "derived" / "22_windows_tasks.f16"
        cache.parent.mkdir(parents=True, exist_ok=True)
    else:
        cache = out / "22_windows_tasks_sandbox.f16"

    in05 = REPO_ROOT / args.in_root / "05_features_tasks_logpsd"
    rec = pd.read_csv(in05 / "recordings.tsv", sep="\t", dtype={"participant_id": str})
    pool_tab = pd.read_csv(in05 / "task_pool.tsv", sep="\t", dtype={"participant_id": str})
    in_test = pool_tab["in_test_set"].astype(str) == "True"
    all_tasks = pool_tab["all_tier_tasks"].astype(str) == "True"
    people = set(pool_tab.loc[(all_tasks & ~in_test) | in_test, "participant_id"])
    rec = rec[rec["participant_id"].isin(people) & rec["task"].isin(tasks)]
    rec = rec.sort_values(["participant_id", "task"]).reset_index(drop=True)
    print(f"{rec['participant_id'].nunique()} people, {len(rec)} recordings to cache")

    index, excl, rec_rows = [], [], []
    n_samp, n_rows = None, 0
    with open(cache, "wb") as fh:
        for k, r in enumerate(rec.itertuples(index=False)):
            eeg_dir = l100 / f"{r.release}_L100_bdf" / r.participant_id / "eeg"
            try:
                raw = mne.io.read_raw_bdf(eeg_dir / f"{r.participant_id}_task-{r.task}_eeg.bdf",
                                          preload=True, verbose=False)
            except Exception as e:  # noqa: BLE001
                excl.append((r.participant_id, r.task, f"BDF unreadable: {type(e).__name__}")); continue
            raw.pick("eeg")
            raw.set_eeg_reference("average", projection=False, verbose=False)
            if any(c not in raw.ch_names for c in cv["channels"]):
                excl.append((r.participant_id, r.task, "channels missing")); continue
            raw.pick(cv["channels"])
            data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
            n_samp = n_samp or int(round(dp["window_s"] * sfreq))
            t_end = data.shape[1] / sfreq
            ev = read_events(eeg_dir / f"{r.participant_id}_task-{r.task}_events.tsv")
            if r.task == "RestingState":
                segs = rest_segments(ev, fc["conditions"], fc["skip_after_instruction_s"], t_end)
            else:
                segs = movie_segment(ev, td["movie_start"], td["movie_stop"], t_end)
            wins = []
            for a, b in segs:
                start, stop = int(round(a * sfreq)), int(round(b * sfreq))
                for s0 in range(start, stop - n_samp + 1, n_samp):
                    wins.append(data[:, s0:s0 + n_samp])
            if not wins:
                excl.append((r.participant_id, r.task, "no complete window")); continue
            x = np.clip(np.stack(wins) / dp["scale_uv"], -dp["clip"], dp["clip"]).astype(np.float16)
            fh.write(x.tobytes(order="C"))
            for w in range(len(x)):
                index.append((n_rows + w, r.participant_id, r.task, w))
            rec_rows.append({"participant_id": r.participant_id, "task": r.task, "first_row": n_rows,
                             "n_windows": len(x), "seconds": r.seconds})
            n_rows += len(x)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1} of {len(rec)} recordings, {n_rows} windows")

    shape = [n_rows, len(cv["channels"]), n_samp]
    if cache.stat().st_size != n_rows * shape[1] * shape[2] * 2:
        raise RuntimeError("Cache size does not match the number of windows written.")
    pd.DataFrame(index, columns=["row", "participant_id", "task", "window"]).to_csv(
        out / "windows_index.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(rec_rows).to_csv(out / "recordings.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "task", "reason"]).to_csv(
        out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")
    loc = ({"cache_file": cache.relative_to(data_root()).as_posix()} if of_record
           else {"cache_file_repo": cache.relative_to(REPO_ROOT).as_posix()})
    write_manifest(out, __file__, args.out_root,
                   inputs={"recordings05_sha256": sha256_file(in05 / "recordings.tsv"),
                           "task_pool05_sha256": sha256_file(in05 / "task_pool.tsv")},
                   extra={**loc, "cache_sha256": sha256_file(cache), "cache_shape": shape,
                          "channels": cv["channels"], "tasks": tasks,
                          "n_participants": int(len({i for _, i, _, _ in index})),
                          "n_recordings": len(rec_rows), "n_excluded": len(excl)})
    print(f"Wrote {out}: {n_rows} windows from {len(rec_rows)} recordings")


if __name__ == "__main__":
    main()

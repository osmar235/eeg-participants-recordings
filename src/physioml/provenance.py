"""Run provenance: every script of record writes run_manifest.json (decision D006)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY_PACKAGES = ["numpy", "scipy", "pandas", "pyyaml", "scikit-learn", "mne", "matplotlib"]


def load_config(path: str | Path = "config/project.yaml") -> dict:
    with open(REPO_ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_root() -> Path:
    """PHYSIOML_DATA_ROOT if set (decision D013), otherwise data/ inside the repository."""
    env = os.environ.get("PHYSIOML_DATA_ROOT")
    return Path(env) if env else REPO_ROOT / "data"


def data_path(cfg: dict, key: str) -> Path:
    return data_root() / cfg["paths"][key]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_files(paths) -> str:
    """One hash over many files, order independent of discovery order."""
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in paths):
        try:
            rel = p.resolve().relative_to(REPO_ROOT)
        except ValueError:
            try:
                rel = p.resolve().relative_to(data_root().resolve())
            except ValueError:
                rel = Path(*p.parts[-3:])
        h.update(rel.as_posix().encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def _versions() -> dict:
    v = {}
    for p in KEY_PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = None
    return v


def output_dir(script_file: str, out_root: str) -> Path:
    d = REPO_ROOT / out_root / Path(script_file).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def _uncommitted(exclude: Path) -> tuple[bool | None, list[str]]:
    """Uncommitted changes, ignoring the script's own output folder (it is written by this run).

    Parses `git status --porcelain -z` without stripping, so paths are never truncated (D041).
    """
    try:
        raw = subprocess.run(["git", "status", "--porcelain", "-z", "--untracked-files=all"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    except Exception:
        return None, []
    try:
        own = exclude.resolve().relative_to(REPO_ROOT).as_posix() + "/"
    except ValueError:
        own = None
    entries, files = raw.split("\0"), []
    i = 0
    while i < len(entries):
        e = entries[i]
        if len(e) > 3:
            files.append(e[3:])
            if e[0] in "RC":          # renames and copies carry the original path as the next entry
                i += 1
        i += 1
    others = [f for f in files if not (own and f.startswith(own))]
    return bool(others), others


def write_manifest(out_dir: Path, script_file: str, out_root: str, inputs: dict | None = None,
                   extra: dict | None = None, config_path: str = "config/project.yaml") -> Path:
    dirty, dirty_files = _uncommitted(out_dir)
    manifest = {
        "script": Path(script_file).name,
        "of_record": Path(out_root).parts[0] == "outputs",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": dirty,
        "git_uncommitted_files": dirty_files[:50],
        "config_sha256": sha256_file(REPO_ROOT / config_path),
        "data_root_from_env": "PHYSIOML_DATA_ROOT" in os.environ,
        "inputs": inputs or {},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _versions(),
        "command": " ".join(sys.argv),
    }
    if extra:
        manifest.update(extra)
    path = out_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    if manifest["of_record"] and dirty:
        print("WARNING: uncommitted changes outside this script's output folder:")
        for f in dirty_files[:20]:
            print("   ", f)
        print("Commit them and rerun before using these numbers.")
    return path

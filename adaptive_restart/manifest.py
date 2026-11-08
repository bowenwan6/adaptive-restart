"""Run manifests: what produced a result (code, protocol, data, software, GPU)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .protocol import PROMPT_PATH, REPO_ROOT, Protocol
from .team import git_commit, team_provenance

PACKAGES = ("vllm", "torch", "transformers", "datasets", "math-verify", "numpy")
# Files whose changes can alter collected trajectories. Editing analysis code
# (evaluate.py, policy.py, ...) or engine memory settings must not block a resume.
COLLECTION_SOURCES = (
    "adaptive_restart/protocol.py", "adaptive_restart/data.py", "adaptive_restart/engine.py",
    "adaptive_restart/fake.py", "adaptive_restart/pat.py", "adaptive_restart/features.py",
    "adaptive_restart/collect_pat.py", "prompt.txt",
)


def package_versions(names=PACKAGES) -> dict:
    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def gpu_info() -> list[str] | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def git_state(path: Path = REPO_ROOT) -> dict:
    try:
        status = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                                capture_output=True, text=True, check=True).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        dirty = None
    return {"commit": git_commit(path), "dirty": dirty}


def source_hashes() -> dict:
    files = sorted((REPO_ROOT / "adaptive_restart").glob("*.py")) + [PROMPT_PATH]
    return {str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def problems_digest(problems) -> dict:
    payload = json.dumps([p.to_json() for p in problems], sort_keys=True, ensure_ascii=False)
    return {"count": len(problems), "uids": [p.uid for p in problems],
            "sha256": hashlib.sha256(payload.encode()).hexdigest()}


def build_manifest(protocol: Protocol, *, kind: str, problems, engine: dict, extra: dict | None = None) -> dict:
    return {
        "format_version": 1,
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol.hash(),
        "problems": problems_digest(problems),
        "engine": engine,
        "git": git_state(),
        "source_sha256": source_hashes(),
        "team_repos": team_provenance(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "gpu": gpu_info(),
        **(extra or {}),
    }


def _resume_view(manifest: dict) -> dict:
    # Compare as stored JSON: tuples in a fresh manifest are lists in a saved one.
    m = json.loads(json.dumps(manifest, ensure_ascii=False))
    sources = m.get("source_sha256") or {}
    return {
        "kind": m.get("kind"),
        "protocol": m.get("protocol"),
        "problems": m.get("problems"),
        "engine": (m.get("engine") or {}).get("name"),
        "collection_sources": {k: sources.get(k) for k in COLLECTION_SOURCES},
    }


def resume_mismatches(old: dict, new: dict) -> list[str]:
    """Names of settings that differ between a saved run and this invocation."""
    a, b = _resume_view(old), _resume_view(new)
    return [key for key in a if a[key] != b[key]]


def write_pip_freeze(path: Path) -> None:
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                capture_output=True, text=True, check=True, timeout=120)
        Path(path).write_text(result.stdout, encoding="utf-8")
    except (OSError, subprocess.SubprocessError) as error:
        Path(path).write_text(f"# pip freeze failed: {error}\n", encoding="utf-8")

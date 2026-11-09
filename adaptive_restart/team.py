"""Find teammates' repositories and import from them -- never copy their code.

* self_consistency (Muyun): the shared MATH-500 scorer ``src.evaluation.math500``
  (``math500-v4-coordinate-spans`` or ``math500-v5-wrapped-labels``).
* budget_forcing (Yuetong): the reasoning-state schema, ``Result`` and helpers in
  ``sllm_exp.methods`` used by Continue v2; Restart mirrors that interface.

Lookup order: explicit path, environment variable (``SC_REPO`` / ``BF_REPO``),
then sibling checkouts: CACTest submodule names first, then clone names.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SC = {
    "env": "SC_REPO",
    "names": ("self_consistency", "self-consistency"),
    "marker": "src/evaluation/math500.py",
    "module": "src.evaluation.math500",
    "hashed": ("src/evaluation/math500.py", "src/evaluation/normalization.py"),
}
BF = {
    "env": "BF_REPO",
    "names": ("budget_forcing", "budget-forcing"),
    "marker": "sllm_exp/methods.py",
    "module": "sllm_exp.methods",
    "hashed": ("sllm_exp/methods.py", "sllm_exp/backend.py"),
}


def _search_roots() -> tuple[Path, ...]:
    parent = REPO_ROOT.parent
    return (parent, parent / "CACTest", parent.parent, parent.parent / "CACTest")


def find_repo(spec: dict, path: str | Path | None = None) -> Path | None:
    if path is not None:
        candidates = [Path(path)]
    elif os.environ.get(spec["env"]):
        candidates = [Path(os.environ[spec["env"]])]
    else:
        candidates = [root / name for root in _search_roots() for name in spec["names"]]
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if (candidate / spec["marker"]).is_file():
            return candidate
    return None


def require_repo(spec: dict, path: str | Path | None = None) -> Path:
    found = find_repo(spec, path)
    if found is None:
        raise FileNotFoundError(
            f"Cannot find {spec['names'][0]} (needs {spec['marker']}). Clone it next to "
            f"this repository, initialise the CACTest submodule, or set {spec['env']}."
        )
    return found


def git_commit(path: str | Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _import_from(root: Path, module_name: str):
    root = root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(module_name)
    loaded = Path(module.__file__).resolve()
    if not loaded.is_relative_to(root):
        raise RuntimeError(f"{module_name} was imported from {loaded}, not from {root}")
    return module


def import_team_scorer(path: str | Path | None = None):
    return _import_from(require_repo(SC, path), SC["module"])


def import_bf_methods(path: str | Path | None = None):
    return _import_from(require_repo(BF, path), BF["module"])


def provenance(spec: dict, path: str | Path | None = None) -> dict | None:
    root = find_repo(spec, path)
    if root is None:
        return None
    return {
        "path": str(root),
        "commit": git_commit(root),
        "sha256": {f: file_sha256(root / f) for f in spec["hashed"] if (root / f).is_file()},
    }


def team_provenance() -> dict:
    return {"self_consistency": provenance(SC), "budget_forcing": provenance(BF)}

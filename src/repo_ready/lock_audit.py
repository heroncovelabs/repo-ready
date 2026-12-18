"""Deterministic, offline audit of ecosystem lockfiles at a repository root.

``audit_lockfiles`` inspects only marker and lock files directly under the
given root and reports one finding per detected ecosystem:

- Python (``pyproject.toml``): ``requirements.lock`` must contain a
  ``--hash=sha256:`` pin;
- Node (``package.json``): ``package-lock.json`` must be a JSON object with a
  numeric ``lockfileVersion`` of at least 2;
- Go (``go.mod``): ``go.sum`` must be present.

Marker and lock files are only considered when they are regular files, never
through a symlink. Messages never echo file contents. No subprocess or network
access is performed.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

PASS = "pass"
WARN = "warn"
FAIL = "fail"

__all__ = ["audit_lockfiles", "PASS", "WARN", "FAIL"]

_PYTHON_MARKER = "pyproject.toml"
_PYTHON_LOCK = "requirements.lock"
_PYTHON_HASH_MARKER = "--hash=sha256:"

_NODE_MARKER = "package.json"
_NODE_LOCK = "package-lock.json"
_NODE_MIN_LOCKFILE_VERSION = 2

_GO_MARKER = "go.mod"
_GO_LOCK = "go.sum"

_STATUS_RANK = {PASS: 0, WARN: 1, FAIL: 2}


def _is_regular_file(path: Path) -> bool:
    """Return whether ``path`` is a regular file and not a symlink."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _read_regular_file(path: Path) -> str | None:
    """Return the text of a regular, non-symlink file, or ``None`` if unavailable."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _finding(ecosystem: str, status: str, path: str, message: str) -> dict:
    return {
        "ecosystem": ecosystem,
        "status": status,
        "path": path,
        "message": message,
    }


def _audit_python(root: Path) -> dict:
    text = _read_regular_file(root / _PYTHON_LOCK)
    if text is None:
        return _finding(
            "python",
            FAIL,
            _PYTHON_LOCK,
            f"{_PYTHON_MARKER} is present but {_PYTHON_LOCK} is missing",
        )
    if _PYTHON_HASH_MARKER in text:
        return _finding(
            "python",
            PASS,
            _PYTHON_LOCK,
            f"{_PYTHON_LOCK} is hash-pinned with {_PYTHON_HASH_MARKER}",
        )
    return _finding(
        "python",
        WARN,
        _PYTHON_LOCK,
        f"{_PYTHON_LOCK} has no {_PYTHON_HASH_MARKER} hash pin",
    )


def _audit_node(root: Path) -> dict:
    text = _read_regular_file(root / _NODE_LOCK)
    if text is None:
        return _finding(
            "node",
            FAIL,
            _NODE_LOCK,
            f"{_NODE_MARKER} is present but {_NODE_LOCK} is missing",
        )
    try:
        data = json.loads(text)
    except ValueError:
        return _finding("node", WARN, _NODE_LOCK, f"{_NODE_LOCK} is not valid JSON")
    if not isinstance(data, dict):
        return _finding("node", WARN, _NODE_LOCK, f"{_NODE_LOCK} is not a JSON object")
    version = data.get("lockfileVersion")
    if (
        isinstance(version, bool)
        or not isinstance(version, (int, float))
        or not (version >= _NODE_MIN_LOCKFILE_VERSION)
    ):
        return _finding(
            "node",
            WARN,
            _NODE_LOCK,
            f"{_NODE_LOCK} lockfileVersion is not a number >= {_NODE_MIN_LOCKFILE_VERSION}",
        )
    return _finding(
        "node",
        PASS,
        _NODE_LOCK,
        f"{_NODE_LOCK} lockfileVersion is >= {_NODE_MIN_LOCKFILE_VERSION}",
    )


def _audit_go(root: Path) -> dict:
    if _is_regular_file(root / _GO_LOCK):
        return _finding("go", PASS, _GO_LOCK, f"{_GO_LOCK} is present")
    return _finding(
        "go",
        FAIL,
        _GO_LOCK,
        f"{_GO_MARKER} is present but {_GO_LOCK} is missing",
    )


def _worst_status(findings: list[dict]) -> str:
    status = PASS
    for finding in findings:
        if _STATUS_RANK[finding["status"]] > _STATUS_RANK[status]:
            status = finding["status"]
    return status


def _result(root, status: str, findings: list[dict]) -> dict:
    summary = {PASS: 0, WARN: 0, FAIL: 0}
    for finding in findings:
        summary[finding["status"]] += 1
    return {
        "root": str(root),
        "status": status,
        "findings": findings,
        "summary": summary,
    }


def audit_lockfiles(root) -> dict:
    """Audit ecosystem lockfiles directly under ``root``.

    ``root`` may be a string or :class:`pathlib.Path`. Only files directly
    under it are considered, and only when they are regular files rather than
    symlinks. Returns a dictionary with the audited root, the worst status,
    one finding per detected ecosystem (Python, Node, Go, then repository),
    and per-status summary counts.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        return _result(
            root,
            FAIL,
            [
                _finding(
                    "repository",
                    FAIL,
                    ".",
                    "repository root is not an existing directory",
                )
            ],
        )

    findings: list[dict] = []
    if _is_regular_file(root_path / _PYTHON_MARKER):
        findings.append(_audit_python(root_path))
    if _is_regular_file(root_path / _NODE_MARKER):
        findings.append(_audit_node(root_path))
    if _is_regular_file(root_path / _GO_MARKER):
        findings.append(_audit_go(root_path))
    return _result(root, _worst_status(findings), findings)
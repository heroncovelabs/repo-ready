"""Deterministic, offline audit of dependency lock files at a repository root.

``audit_lockfiles`` inspects only files directly under ``repo_root`` and reports:

- ``LOCK001``: a ``requirements.lock`` requirement without any ``--hash=`` (``error``);
- ``LOCK002``: a ``requirements.lock`` requirement that is not pinned to one
  exact version with ``==``/``===`` (ranges, wildcards, editables) (``error``);
- ``LOCK003``: a ``package-lock.json`` whose ``lockfileVersion`` is missing or
  below 3 (``warn``);
- ``LOCK004``: a ``package-lock.json`` containing darwin-arm64 platform packages
  but none for linux-x64, which usually breaks Linux CI installs (``warn``);
- ``LOCK005``: a ``package-lock.json`` registry package without ``integrity`` (``error``);
- ``LOCK006``: a ``package-lock.json`` that is not a valid JSON object (``error``);
- ``LOCK007``: ``go.mod`` without ``go.sum`` (``error``);
- ``LOCK008``: ``Cargo.toml`` without ``Cargo.lock`` (``error``).

Lock files are only read when they are regular files, never through a symlink.
Messages name packages but never echo URLs, index options or other raw lines,
which may carry credentials. No subprocess or network access is performed.
"""

from __future__ import annotations

import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WARN = "warn"
ERROR = "error"

LOCK001 = "LOCK001"
LOCK002 = "LOCK002"
LOCK003 = "LOCK003"
LOCK004 = "LOCK004"
LOCK005 = "LOCK005"
LOCK006 = "LOCK006"
LOCK007 = "LOCK007"
LOCK008 = "LOCK008"

REQUIREMENTS_LOCK = "requirements.lock"
PACKAGE_LOCK = "package-lock.json"
MIN_NPM_LOCKFILE_VERSION = 3
MAX_LISTED_PACKAGES = 5

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXACT_PIN_RE = re.compile(r"^===?\s*[^\s,*;<>=!~]+\s*(?:;.*)?$")
_EDITABLE_OPTIONS = ("-e", "--editable")


@dataclass(frozen=True)
class LockFinding:
    """One lock-file problem located by repository-relative path and 1-based line.

    ``line`` is ``0`` when the finding applies to the whole file.
    """

    rule_id: str
    severity: str
    relpath: str
    line: int
    message: str


def audit_lockfiles(repo_root: Path) -> list[LockFinding]:
    """Return deduplicated findings sorted by ``(relpath, line, rule_id, message)``."""
    root = Path(repo_root)
    findings: set[LockFinding] = set()

    requirements = _read_regular_file(root / REQUIREMENTS_LOCK)
    if requirements is not None:
        findings.update(_audit_requirements(requirements))

    package_lock = _read_regular_file(root / PACKAGE_LOCK)
    if package_lock is not None:
        findings.update(_audit_package_lock(package_lock))

    for manifest, lock, rule_id in (("go.mod", "go.sum", LOCK007), ("Cargo.toml", "Cargo.lock", LOCK008)):
        if (root / manifest).is_file() and not (root / lock).is_file():
            findings.add(LockFinding(rule_id, ERROR, manifest, 0, f"{manifest} has no {lock}"))

    return sorted(findings, key=lambda f: (f.relpath, f.line, f.rule_id, f.message))


def _read_regular_file(path: Path) -> str | None:
    """Return the text of a regular, non-symlink file, or ``None`` if unavailable."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations and strip comments, keeping each start line."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = lineno
        line = _COMMENT_RE.sub("", raw)
        if line.rstrip().endswith("\\"):
            buffer.append(line.rstrip()[:-1])
            continue
        buffer.append(line)
        lines.append((start, " ".join(buffer).strip()))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer).strip()))
    return [(lineno, line) for lineno, line in lines if line]


def _audit_requirements(text: str) -> list[LockFinding]:
    """Report requirements without a ``--hash=`` digest or an exact version pin."""
    findings: list[LockFinding] = []
    for lineno, line in _logical_lines(text):
        tokens = line.split()
        if tokens[0] in _EDITABLE_OPTIONS or tokens[0].startswith("--editable="):
            findings.append(
                LockFinding(LOCK002, ERROR, REQUIREMENTS_LOCK, lineno, "editable requirement is not pinned")
            )
            continue
        if line.startswith("-"):
            continue  # Pip options such as --index-url may embed credentials; never echo them.
        requirement = line.split(" --", 1)[0].strip()
        match = _NAME_RE.match(requirement)
        name = match.group(0) if match else "<unparseable>"
        if not any(token.startswith("--hash=") and len(token) > len("--hash=") for token in tokens):
            findings.append(
                LockFinding(LOCK001, ERROR, REQUIREMENTS_LOCK, lineno, f"{name} has no --hash= digest")
            )
        if match is None or not _is_exact_pin(requirement[match.end() :]):
            findings.append(
                LockFinding(LOCK002, ERROR, REQUIREMENTS_LOCK, lineno, f"{name} is not pinned to an exact version")
            )
    return findings


def _is_exact_pin(spec: str) -> bool:
    """Return whether a requirement suffix pins one version or one direct artifact."""
    spec = re.sub(r"^\s*\[[^\]]*\]", "", spec).strip()
    if spec.startswith("@"):
        return bool(spec[1:].strip())
    return bool(_EXACT_PIN_RE.match(spec))


def _audit_package_lock(text: str) -> list[LockFinding]:
    """Report malformed JSON, old ``lockfileVersion``, platform gaps and missing integrity."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return [LockFinding(LOCK006, ERROR, PACKAGE_LOCK, 0, "package-lock.json is not a valid JSON object")]

    findings: list[LockFinding] = []
    version = data.get("lockfileVersion")
    if isinstance(version, bool) or not isinstance(version, int) or version < MIN_NPM_LOCKFILE_VERSION:
        shown = version if isinstance(version, int) and not isinstance(version, bool) else "missing"
        findings.append(
            LockFinding(
                LOCK003,
                WARN,
                PACKAGE_LOCK,
                0,
                f"lockfileVersion is {shown}; expected >= {MIN_NPM_LOCKFILE_VERSION}",
            )
        )

    packages = data.get("packages")
    if not isinstance(packages, dict):
        return findings

    darwin_arm64: list[str] = []
    has_linux_x64 = False
    for path in sorted(packages):
        entry = packages[path]
        if not path or not isinstance(entry, dict):
            continue
        if _targets(path, entry, "darwin", "arm64"):
            darwin_arm64.append(path)
        if _targets(path, entry, "linux", "x64"):
            has_linux_x64 = True
        if _needs_integrity(entry) and not entry.get("integrity"):
            findings.append(LockFinding(LOCK005, ERROR, PACKAGE_LOCK, 0, f"{path} has no integrity hash"))

    if darwin_arm64 and not has_linux_x64:
        listed = ", ".join(darwin_arm64[:MAX_LISTED_PACKAGES])
        more = len(darwin_arm64) - MAX_LISTED_PACKAGES
        suffix = f" and {more} more" if more > 0 else ""
        findings.append(
            LockFinding(
                LOCK004,
                WARN,
                PACKAGE_LOCK,
                0,
                f"darwin-arm64 packages without a linux-x64 counterpart: {listed}{suffix}",
            )
        )
    return findings


def _targets(path: str, entry: dict[str, Any], os_name: str, cpu: str) -> bool:
    """Return whether a lock entry is a platform-specific package for ``os_name``-``cpu``."""
    if path.rsplit("/", 1)[-1].endswith(f"{os_name}-{cpu}"):
        return True
    os_values = entry.get("os")
    cpu_values = entry.get("cpu")
    return (
        isinstance(os_values, list)
        and isinstance(cpu_values, list)
        and os_name in os_values
        and cpu in cpu_values
    )


def _needs_integrity(entry: dict[str, Any]) -> bool:
    """Return whether an entry is a fetched package rather than a link, bundle or local path."""
    if entry.get("link") or entry.get("inBundle"):
        return False
    resolved = entry.get("resolved")
    if isinstance(resolved, str):
        return resolved.startswith(("http://", "https://"))
    return "version" in entry

"""Audit MIT release packaging manifests for proprietary engine paths.

The public repo ships under the MIT license; the engine lives in the private
repo.  This module checks that no path belonging to a proprietary prefix is
listed by a release manifest of the public repo.

Two manifest styles are understood:

* plain lists: one path per line, ``#`` comments and blank lines ignored;
* ``MANIFEST.in`` directives.  Only positive directives (``include``,
  ``recursive-include``, ``global-include``, ``graft``) can introduce a
  violation; ``exclude``/``prune`` style directives are ignored.

Matching is done on normalised POSIX paths, case-sensitively, by path
components: prefix ``engine`` matches ``engine`` and ``engine/x.py`` but not
``engine_docs/x.py``.  Glob entries are matched component-wise with
:mod:`fnmatch`.  No file tree is consulted, so a bare basename pattern such as
``recursive-include . *.py`` is not reported; name the proprietary path
explicitly to be caught.  Pure standard library, deterministic output.
"""

from __future__ import annotations

import fnmatch
import os
from collections.abc import Iterable

__all__ = [
    "ManifestAuditError",
    "audit_manifest_files",
    "audit_manifest_lines",
    "normalize_path",
]

_POSITIVE = {"include", "recursive-include", "global-include", "graft"}
_DIRECTIVES = _POSITIVE | {"exclude", "recursive-exclude", "global-exclude", "prune"}
_GLOB_CHARS = "*?["


class ManifestAuditError(ValueError):
    """Raised for invalid audit input."""


def normalize_path(path: str) -> str:
    """Return ``path`` as a clean relative POSIX path (``''`` if empty)."""
    parts: list[str] = []
    for part in path.strip().replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def _normalize_prefixes(prefixes: Iterable[str]) -> list[str]:
    if isinstance(prefixes, str):
        raise ManifestAuditError("proprietary_paths must be an iterable of strings")
    result = sorted({normalize_path(p) for p in prefixes} - {""})
    if not result:
        raise ManifestAuditError("at least one proprietary path is required")
    return result


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _match(path: str, prefix: str, tree: bool) -> bool:
    """Does ``path`` (maybe a glob) select something inside ``prefix``?"""
    if not any(c in path for c in _GLOB_CHARS):
        return _under(path, prefix) or (tree and _under(prefix, path))
    pparts = path.split("/")
    xparts = prefix.split("/")
    n = min(len(pparts), len(xparts))
    if not all(fnmatch.fnmatchcase(x, p) for x, p in zip(xparts[:n], pparts[:n])):
        return False
    # Pattern at/below the prefix always selects inside it; a shallower
    # pattern selects an ancestor directory, which only a tree entry pulls in.
    return len(pparts) >= len(xparts) or tree


def _entries(line: str) -> list[tuple[str, str]]:
    """Return ``(kind, value)`` pairs for a manifest line (positive only)."""
    tokens = line.split()
    head = tokens[0].lower()
    if head not in _DIRECTIVES:
        return [("path", line)]
    args = tokens[1:]
    if head == "include":
        return [("path", a) for a in args]
    if head == "graft":
        return [("tree", a) for a in args]
    if head == "global-include":
        return [("path", a) for a in args if "/" in a.strip("/")]
    if head == "recursive-include" and args:
        base = normalize_path(args[0])
        return [("path", base + "/" + a if base else a) for a in args[1:]]
    return []


def _violation(kind: str, value: str, prefixes: list[str]) -> str | None:
    path = normalize_path(value)
    if not path:
        return None
    for prefix in prefixes:
        if _match(path, prefix, kind == "tree"):
            return prefix
    return None


def audit_manifest_lines(
    lines: Iterable[str],
    proprietary_paths: Iterable[str],
    *,
    source: str = "<manifest>",
) -> dict:
    """Audit manifest ``lines`` and return a report dictionary.

    Keys: ``source``, ``proprietary_paths``, ``entries_checked``,
    ``violations`` (sorted dicts with ``source``, ``line``, ``entry``,
    ``matched``) and ``ok``.
    """
    prefixes = _normalize_prefixes(proprietary_paths)
    violations: list[dict] = []
    checked = 0
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        for kind, value in _entries(line):
            checked += 1
            matched = _violation(kind, value, prefixes)
            if matched is not None:
                violations.append(
                    {"source": source, "line": lineno, "entry": value, "matched": matched}
                )
    violations.sort(key=lambda v: (v["line"], v["entry"], v["matched"]))
    return {
        "source": source,
        "proprietary_paths": prefixes,
        "entries_checked": checked,
        "violations": violations,
        "ok": not violations,
    }


def audit_manifest_files(
    root: str | os.PathLike[str],
    manifest_files: Iterable[str],
    proprietary_paths: Iterable[str],
) -> dict:
    """Audit manifest files (relative to ``root``) and aggregate the result.

    Missing or unreadable manifests raise :class:`ManifestAuditError`.
    """
    prefixes = _normalize_prefixes(proprietary_paths)
    if isinstance(manifest_files, str):
        raise ManifestAuditError("manifest_files must be an iterable of strings")
    names = sorted({normalize_path(m) for m in manifest_files} - {""})
    if not names:
        raise ManifestAuditError("at least one manifest file is required")
    violations: list[dict] = []
    checked = 0
    for name in names:
        path = os.path.join(os.fspath(root), *name.split("/"))
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            raise ManifestAuditError(f"cannot read manifest {name}: {exc}") from exc
        sub = audit_manifest_lines(text.splitlines(), prefixes, source=name)
        checked += sub["entries_checked"]
        violations.extend(sub["violations"])
    violations.sort(key=lambda v: (v["source"], v["line"], v["entry"], v["matched"]))
    return {
        "manifests": names,
        "proprietary_paths": prefixes,
        "entries_checked": checked,
        "violations": violations,
        "ok": not violations,
    }

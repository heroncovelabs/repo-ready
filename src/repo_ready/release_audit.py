"""Check that a repository is ready to be tagged and released.

``audit_release_readiness`` runs four independent checks and returns a plain
``dict`` so the result can be serialized directly to JSON:

- ``version``: ``pyproject.toml`` and ``package.json`` declare the same version
  string (at least one of them must declare one);
- ``changelog``: ``CHANGELOG`` (or, failing that, ``README``) has a heading for
  the release version followed by at least one non-blank line;
- ``license``: the LICENSE file opens with a recognized MIT/OSI license header
  and contains no unfilled template placeholders such as ``[year]``;
- ``artifacts``: none of the supplied file paths is a build artifact that
  should not be committed (``*.pyc``, ``__pycache__``, ``.DS_Store``).

Only the Python standard library is used.  Problems are reported as sorted
messages that name files but never echo their contents.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = ["audit_release_readiness"]

CHANGELOG_NAMES: tuple[str, ...] = ("CHANGELOG.md", "CHANGELOG", "CHANGELOG.rst", "CHANGES.md", "HISTORY.md")
README_NAMES: tuple[str, ...] = ("README.md", "README", "README.rst")
LICENSE_NAMES: tuple[str, ...] = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")

ARTIFACT_DIRS = frozenset({"__pycache__"})
ARTIFACT_NAMES = frozenset({".DS_Store"})
ARTIFACT_SUFFIXES: tuple[str, ...] = (".pyc",)

# Opening lines of OSI-approved licenses, matched against the first non-blank
# line of the LICENSE file.
_LICENSE_HEADERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MIT", re.compile(r"^(the\s+)?mit\s+license\b", re.IGNORECASE)),
    ("Apache-2.0", re.compile(r"^apache\s+license\b", re.IGNORECASE)),
    ("BSD", re.compile(r"^bsd\s+[0-9]-clause\s+license\b", re.IGNORECASE)),
    ("ISC", re.compile(r"^isc\s+license\b", re.IGNORECASE)),
    ("MPL-2.0", re.compile(r"^mozilla\s+public\s+license\b", re.IGNORECASE)),
    ("LGPL", re.compile(r"^gnu\s+lesser\s+general\s+public\s+license\b", re.IGNORECASE)),
    ("AGPL", re.compile(r"^gnu\s+affero\s+general\s+public\s+license\b", re.IGNORECASE)),
    ("GPL", re.compile(r"^gnu\s+general\s+public\s+license\b", re.IGNORECASE)),
    ("Unlicense", re.compile(r"^this\s+is\s+free\s+and\s+unencumbered\s+software\b", re.IGNORECASE)),
)
# Bare MIT text often starts with the copyright line instead of a title.
_MIT_BODY = re.compile(r"permission\s+is\s+hereby\s+granted,\s+free\s+of\s+charge", re.IGNORECASE)
_COPYRIGHT_LINE = re.compile(r"^copyright\b", re.IGNORECASE)
_PLACEHOLDER = re.compile(
    r"\[(?:year|yyyy|fullname|name|owner|author|copyright holders?)\]"
    r"|<(?:year|yyyy|fullname|name|owner|author|copyright holders?)>"
    r"|\{(?:year|yyyy|fullname|name|owner|author)\}",
    re.IGNORECASE,
)

_MD_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^*+#])\1{2,}\s*$")
_ANY_VERSION = re.compile(r"(?<![\w.])v?\d+\.\d+(?:\.\d+)?(?:[-+.][0-9A-Za-z.+-]+)?(?![\w.])")


def audit_release_readiness(root: str | os.PathLike[str], files: Iterable[str] | None = None) -> dict[str, Any]:
    """Audit the repository at ``root`` for release readiness.

    ``files`` lists repository-relative paths (for example the output of
    ``git ls-files``) to scan for committed artifacts; when omitted, every
    file under ``root`` except the ``.git`` directory is scanned.

    Returns a dict with ``ok`` (all checks passed), ``version`` (the agreed
    version or ``None``), ``checks`` (per-check details, each with its own
    ``ok`` and sorted ``problems``) and ``problems`` (all problems, sorted).
    """
    base = Path(root)
    if not base.is_dir():
        raise ValueError("root is not a directory")

    version_check = _check_version(base)
    checks = {
        "version": version_check,
        "changelog": _check_changelog(base, version_check["version"]),
        "license": _check_license(base),
        "artifacts": _check_artifacts(_walk(base) if files is None else files),
    }
    problems = sorted(problem for check in checks.values() for problem in check["problems"])
    return {
        "ok": not problems,
        "version": version_check["version"],
        "checks": checks,
        "problems": problems,
    }


def _check_version(base: Path) -> dict[str, Any]:
    problems: list[str] = []
    sources: dict[str, str] = {}

    pyproject = base / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(_read(pyproject))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            problems.append("pyproject.toml: could not be parsed")
        else:
            project = data.get("project")
            poetry = data.get("tool", {}).get("poetry") if isinstance(data.get("tool"), dict) else None
            for table in (project, poetry):
                if isinstance(table, dict) and "version" in table:
                    _record_version(sources, problems, "pyproject.toml", table["version"])
                    break

    package_json = base / "package.json"
    if package_json.is_file():
        try:
            data = json.loads(_read(package_json))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            problems.append("package.json: could not be parsed")
        else:
            if isinstance(data, dict) and "version" in data:
                _record_version(sources, problems, "package.json", data["version"])

    version: str | None = None
    distinct = set(sources.values())
    if len(distinct) > 1:
        problems.append("version mismatch between " + " and ".join(sorted(sources)))
    elif distinct:
        version = distinct.pop()
    elif not problems:
        problems.append("no version declared in pyproject.toml or package.json")

    return {"ok": not problems, "version": version, "sources": sources, "problems": sorted(problems)}


def _record_version(sources: dict[str, str], problems: list[str], name: str, value: object) -> None:
    if isinstance(value, str) and value.strip():
        sources[name] = value.strip()
    else:
        problems.append(f"{name}: version is not a non-empty string")


def _check_changelog(base: Path, version: str | None) -> dict[str, Any]:
    target = "the release version" if version else "a version"
    for names in (CHANGELOG_NAMES, README_NAMES):
        path = _first_file(base, names)
        if path is None:
            continue
        try:
            text = _read(path)
        except (OSError, UnicodeDecodeError):
            continue
        if _has_version_section(text, version):
            return {"ok": True, "source": path.name, "problems": []}
    return {
        "ok": False,
        "source": None,
        "problems": [f"no non-empty CHANGELOG or README section for {target}"],
    }


def _has_version_section(text: str, version: str | None) -> bool:
    """Return True when a heading naming ``version`` is followed by content.

    Markdown ``#`` headings and reStructuredText underlined headings are
    recognized.  With no known version, any version-like heading counts.
    """
    if version:
        pattern = re.compile(r"(?<![\w.])v?" + re.escape(version) + r"(?![\w.])")
    else:
        pattern = _ANY_VERSION
    lines = text.splitlines()
    headings = _heading_spans(lines)
    for index, (title, body_start, _) in enumerate(headings):
        if not pattern.search(title):
            continue
        body_end = headings[index + 1][2] if index + 1 < len(headings) else len(lines)
        if any(line.strip() for line in lines[body_start:body_end]):
            return True
    return False


def _heading_spans(lines: list[str]) -> list[tuple[str, int, int]]:
    """Return ``(title, body_start, heading_start)`` for every heading line."""
    spans: list[tuple[str, int, int]] = []
    for number, line in enumerate(lines):
        match = _MD_HEADING.match(line)
        if match:
            spans.append((match.group(1), number + 1, number))
        elif number > 0 and lines[number - 1].strip() and _RST_UNDERLINE.match(line):
            spans.append((lines[number - 1].strip(), number + 1, number - 1))
    return spans


def _check_license(base: Path) -> dict[str, Any]:
    path = _first_file(base, LICENSE_NAMES)
    if path is None:
        return {"ok": False, "path": None, "license": None, "problems": ["no LICENSE file found"]}
    try:
        text = _read(path)
    except (OSError, UnicodeDecodeError):
        return {"ok": False, "path": path.name, "license": None, "problems": [f"{path.name}: could not be read"]}

    problems: list[str] = []
    header = next((line.strip() for line in text.splitlines() if line.strip()), "")
    license_id = next((spdx for spdx, regex in _LICENSE_HEADERS if regex.match(header)), None)
    if license_id is None and _COPYRIGHT_LINE.match(header) and _MIT_BODY.search(text):
        license_id = "MIT"
    if license_id is None:
        problems.append(f"{path.name}: header is not a recognized MIT/OSI license")
    if _PLACEHOLDER.search(text):
        problems.append(f"{path.name}: contains unfilled template placeholders")
    return {"ok": not problems, "path": path.name, "license": license_id, "problems": problems}


def _check_artifacts(files: Iterable[str]) -> dict[str, Any]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    matches = sorted({path for path in (str(f).replace("\\", "/") for f in files) if _is_artifact(path)})
    problems = [f"uncommitted artifact tracked: {path}" for path in matches]
    return {"ok": not matches, "matches": matches, "problems": problems}


def _is_artifact(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    if any(part in ARTIFACT_DIRS for part in parts):
        return True
    name = parts[-1]
    return name in ARTIFACT_NAMES or name.endswith(ARTIFACT_SUFFIXES)


def _walk(base: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        rel = Path(dirpath).relative_to(base)
        found.extend((rel / name).as_posix() for name in filenames)
    return found


def _first_file(base: Path, names: tuple[str, ...]) -> Path | None:
    return next((base / name for name in names if (base / name).is_file()), None)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")

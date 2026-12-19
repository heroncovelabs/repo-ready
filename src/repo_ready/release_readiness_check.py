"""Pre-release checklist auditor for Python packages.

``check_release_readiness`` inspects a repository root and reports every
problem that should block tagging a release, grouped into four checks:

- ``version``: every place that declares the package version
  (``pyproject.toml``, ``setup.cfg``, ``package.json`` and the package's
  ``__version__``) holds a valid Semantic Versioning 2.0.0 string and they all
  agree with each other (and with ``expected_version`` when given);
- ``changelog``: a changelog file has a heading for the release version, the
  entry has at least one non-blank line, and it is the newest versioned entry;
- ``license``: a non-empty LICENSE (or COPYING) file is present;
- ``metadata``: ``pyproject.toml`` has a valid ``[project]`` table with a
  well-formed name, a real description, a declared license, a
  ``requires-python`` bound and a readme that exists on disk.

Only the Python standard library is used.  Issues are sorted, so identical
repositories always yield identical reports, and messages name files and
fields but echo no file contents other than declared version strings.
"""

from __future__ import annotations

import ast
import configparser
import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ReadinessIssue",
    "ReadinessReport",
    "check_release_readiness",
    "is_semver",
]

CHECKS: tuple[str, ...] = ("version", "changelog", "license", "metadata")
CHANGELOG_NAMES: tuple[str, ...] = ("CHANGELOG.md", "CHANGELOG.rst", "CHANGELOG", "CHANGES.md", "HISTORY.md")
LICENSE_NAMES: tuple[str, ...] = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "COPYING")

# Official Semantic Versioning 2.0.0 grammar (https://semver.org).
_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)
_HEADING_VERSION = re.compile(r"(?<![\w.])v?(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)(?![\w.])")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# PEP 508 project names: ASCII letters, digits, ``.``, ``_`` and ``-``,
# starting and ending with a letter or digit.
_PROJECT_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PLACEHOLDER = re.compile(r"\b(?:TODO|FIXME|TBD|XXX)\b|add your description here|lorem ipsum", re.IGNORECASE)


@dataclass(frozen=True, order=True)
class ReadinessIssue:
    """One problem that blocks the release."""

    check: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"check": self.check, "path": self.path, "message": self.message}


@dataclass(frozen=True)
class ReadinessReport:
    """Outcome of :func:`check_release_readiness`.

    ``version`` is the agreed release version, or ``None`` when no consistent
    valid version was found.  ``versions`` maps each declaring file to the raw
    version string it holds.
    """

    version: str | None
    versions: dict[str, str]
    issues: tuple[ReadinessIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def failed_checks(self) -> list[str]:
        """Names of checks with at least one issue, in :data:`CHECKS` order."""
        failed = {issue.check for issue in self.issues}
        return [name for name in CHECKS if name in failed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "version": self.version,
            "versions": dict(sorted(self.versions.items())),
            "failed_checks": self.failed_checks(),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def is_semver(value: object) -> bool:
    """Return whether ``value`` is a string in strict SemVer 2.0.0 form."""
    return isinstance(value, str) and _SEMVER.match(value) is not None


def check_release_readiness(
    root: str | os.PathLike[str],
    expected_version: str | None = None,
) -> ReadinessReport:
    """Audit the repository at ``root`` and return a :class:`ReadinessReport`.

    ``expected_version`` (for example the tag about to be pushed, with or
    without a leading ``v``) must match every declared version when given.
    """
    base = Path(root)
    if not base.is_dir():
        raise ValueError("root is not a directory")
    if expected_version is not None:
        expected_version = expected_version.removeprefix("v")

    issues: list[ReadinessIssue] = []
    project = _load_project(base, issues)
    versions = _collect_versions(base, project, issues)
    version = _check_versions(versions, expected_version, issues)
    if version is not None:
        _check_changelog(base, version, issues)
    _check_license(base, issues)
    if project is not None:
        _check_metadata(base, project, issues)
    return ReadinessReport(version=version, versions=versions, issues=tuple(sorted(set(issues))))


def _load_project(base: Path, issues: list[ReadinessIssue]) -> dict[str, Any] | None:
    path = base / "pyproject.toml"
    if not path.is_file():
        issues.append(ReadinessIssue("metadata", "pyproject.toml", "file is missing"))
        return None
    try:
        data = tomllib.loads(_read(path))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        issues.append(ReadinessIssue("metadata", "pyproject.toml", "could not be parsed"))
        return None
    project = data.get("project")
    if not isinstance(project, dict):
        issues.append(ReadinessIssue("metadata", "pyproject.toml", "has no [project] table"))
        return None
    return project


def _collect_versions(base: Path, project: dict[str, Any] | None, issues: list[ReadinessIssue]) -> dict[str, str]:
    versions: dict[str, str] = {}

    if project is not None and "version" in project:
        _record(versions, issues, "pyproject.toml", project["version"])

    setup_cfg = base / "setup.cfg"
    if setup_cfg.is_file():
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(_read(setup_cfg))
        except (OSError, UnicodeDecodeError, configparser.Error):
            issues.append(ReadinessIssue("version", "setup.cfg", "could not be parsed"))
        else:
            value = parser.get("metadata", "version", fallback=None)
            # ``attr:`` and ``file:`` directives point at another source.
            if value is not None and not value.startswith(("attr:", "file:")):
                _record(versions, issues, "setup.cfg", value)

    package_json = base / "package.json"
    if package_json.is_file():
        try:
            data = json.loads(_read(package_json))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            issues.append(ReadinessIssue("version", "package.json", "could not be parsed"))
        else:
            if isinstance(data, dict) and "version" in data:
                _record(versions, issues, "package.json", data["version"])

    if project is not None and isinstance(project.get("name"), str):
        _collect_dunder_version(base, project["name"], versions, issues)
    return versions


def _collect_dunder_version(base: Path, name: str, versions: dict[str, str], issues: list[ReadinessIssue]) -> None:
    package = re.sub(r"[-.]+", "_", name).lower()
    for candidate in (f"src/{package}/__init__.py", f"{package}/__init__.py"):
        path = base / candidate
        if not path.is_file():
            continue
        try:
            tree = ast.parse(_read(path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            issues.append(ReadinessIssue("version", candidate, "could not be parsed"))
            return
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
                and isinstance(node.value, ast.Constant)
            ):
                _record(versions, issues, candidate, node.value.value)
        return


def _record(versions: dict[str, str], issues: list[ReadinessIssue], source: str, value: object) -> None:
    if not isinstance(value, str):
        issues.append(ReadinessIssue("version", source, "version is not a string"))
        return
    versions[source] = value
    if not is_semver(value):
        issues.append(ReadinessIssue("version", source, f"version {value!r} is not valid semver"))


def _check_versions(versions: dict[str, str], expected: str | None, issues: list[ReadinessIssue]) -> str | None:
    if not versions:
        issues.append(ReadinessIssue("version", "", "no version declared in any known file"))
        return None
    distinct = sorted(set(versions.values()))
    if len(distinct) > 1:
        detail = ", ".join(f"{source}={value}" for source, value in sorted(versions.items()))
        issues.append(ReadinessIssue("version", "", f"versions disagree: {detail}"))
        return None
    version = distinct[0]
    if expected is not None and version != expected:
        issues.append(ReadinessIssue("version", "", f"declared version {version} does not match expected {expected}"))
        return None
    return version if is_semver(version) else None


def _check_changelog(base: Path, version: str, issues: list[ReadinessIssue]) -> None:
    name = next((name for name in CHANGELOG_NAMES if (base / name).is_file()), None)
    if name is None:
        issues.append(ReadinessIssue("changelog", "", "no changelog file found"))
        return
    try:
        lines = _read(base / name).splitlines()
    except (OSError, UnicodeDecodeError):
        issues.append(ReadinessIssue("changelog", name, "could not be read"))
        return

    headings = _version_headings(lines)
    entry = next((h for h in headings if h[2] == version), None)
    if entry is None:
        issues.append(ReadinessIssue("changelog", name, f"no entry for version {version}"))
        return
    if headings[0][2] != version:
        issues.append(ReadinessIssue("changelog", name, f"entry for {version} is not the newest version entry"))

    index, level, _ = entry
    for line in lines[index + 1 :]:
        match = _MD_HEADING.match(line)
        if match and len(match.group(1)) <= level:
            break
        if line.strip() and not match:
            return
    issues.append(ReadinessIssue("changelog", name, f"entry for {version} is empty"))


def _version_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return ``(line index, heading level, version)`` for versioned headings."""
    headings = []
    for index, line in enumerate(lines):
        match = _MD_HEADING.match(line)
        if match is None:
            continue
        found = _HEADING_VERSION.search(match.group(2))
        if found is not None:
            headings.append((index, len(match.group(1)), found.group(1)))
    return headings


def _check_license(base: Path, issues: list[ReadinessIssue]) -> None:
    name = next((name for name in LICENSE_NAMES if (base / name).is_file()), None)
    if name is None:
        issues.append(ReadinessIssue("license", "", "no LICENSE file found"))
    elif not (base / name).read_bytes().strip():
        issues.append(ReadinessIssue("license", name, "file is empty"))


def _check_metadata(base: Path, project: dict[str, Any], issues: list[ReadinessIssue]) -> None:
    def problem(message: str) -> None:
        issues.append(ReadinessIssue("metadata", "pyproject.toml", message))

    name = project.get("name")
    if not isinstance(name, str) or not name:
        problem("project.name is missing")
    elif not _PROJECT_NAME.match(name):
        problem("project.name is not a valid package name")

    if "version" not in project and "version" not in project.get("dynamic", []):
        problem("project.version is neither set nor declared dynamic")

    description = project.get("description")
    if not isinstance(description, str) or not description.strip():
        problem("project.description is missing")
    elif _PLACEHOLDER.search(description):
        problem("project.description contains placeholder text")

    classifiers = project.get("classifiers", [])
    has_classifier = isinstance(classifiers, list) and any(
        isinstance(item, str) and item.startswith("License ::") for item in classifiers
    )
    if not (project.get("license") or project.get("license-files") or has_classifier):
        problem("project.license is not declared")

    if not project.get("requires-python"):
        problem("project.requires-python is not set")

    readme = project.get("readme")
    readme_file = readme.get("file") if isinstance(readme, dict) else readme
    if readme is None:
        problem("project.readme is not set")
    elif isinstance(readme_file, str) and not (base / readme_file).is_file():
        problem("project.readme points to a missing file")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")

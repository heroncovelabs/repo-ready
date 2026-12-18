"""Detect SPDX license identifiers and flag license metadata mismatches.

Only the Python standard library is used. No network access is performed and
file contents are never echoed into findings, so nothing sensitive leaks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "SUPPORTED_IDS",
    "LicenseFile",
    "LicenseSummary",
    "audit_license_compliance",
    "audit_repository_license",
    "detect_repo_license",
    "detect_spdx_from_text",
    "normalize_spdx",
]

DEFAULT_ALLOWED_SPDX: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause")

SUPPORTED_IDS: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause", "GPL-3.0")

_CANONICAL: dict[str, str] = {spdx.lower(): spdx for spdx in SUPPORTED_IDS}
_MAX_LICENSE_BYTES = 1_000_000


@dataclass(frozen=True)
class LicenseFile:
    """A LICENSE* file found at the repository root and its detected identifier."""

    relpath: str
    spdx_id: str | None


@dataclass(frozen=True)
class LicenseSummary:
    """Result of auditing a repository's license declarations.

    Attributes:
        license_files: LICENSE* files found, sorted by name.
        file_ids: Distinct SPDX ids detected in LICENSE files, sorted.
        pyproject_id: Normalized id declared in pyproject.toml, if any.
        package_json_id: Normalized id declared in package.json, if any.
        findings: Sorted, human-readable mismatch or missing-license messages.
    """

    license_files: tuple[LicenseFile, ...] = ()
    file_ids: tuple[str, ...] = ()
    pyproject_id: str | None = None
    package_json_id: str | None = None
    findings: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """True when no findings were raised."""
        return not self.findings


def normalize_spdx(value: str) -> str | None:
    """Map a declared license string to a supported SPDX id, or None if unknown."""
    return _CANONICAL.get(value.strip().lower())


def detect_spdx_from_text(text: str) -> str | None:
    """Identify a supported SPDX license from the text of a LICENSE file.

    Checks are ordered from most to least specific so that, for example, the
    BSD-3-Clause "Neither the name" clause is not confused with MIT.
    """
    if re.search(r"GNU GENERAL PUBLIC LICENSE\s+Version 3", text, re.IGNORECASE):
        return "GPL-3.0"
    if re.search(r"Apache License\s+Version 2\.0", text, re.IGNORECASE):
        return "Apache-2.0"
    if re.search(r"Redistribution and use in source and binary forms", text, re.IGNORECASE) and re.search(
        r"neither the name", text, re.IGNORECASE
    ):
        return "BSD-3-Clause"
    if re.search(r"\bMIT License\b", text, re.IGNORECASE) or re.search(
        r"Permission is hereby granted, free of charge", text, re.IGNORECASE
    ):
        return "MIT"
    return None


def _read_text(path: Path) -> str | None:
    """Read a small text file, returning None when unreadable or oversized."""
    try:
        if path.stat().st_size > _MAX_LICENSE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _pyproject_license(path: Path) -> str | None:
    """Extract the [project] license string from pyproject.toml, if present."""
    text = _read_text(path)
    if text is None:
        return None
    section = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    if section is None:
        return None
    match = re.search(
        r"^license\s*=\s*(?:\{\s*text\s*=\s*)?[\"']([^\"']*)[\"']",
        section.group(1),
        re.MULTILINE,
    )
    return match.group(1) if match else None


def _package_json_license(path: Path) -> tuple[str | None, bool]:
    """Return (declared license, parse_ok) for package.json."""
    text = _read_text(path)
    if text is None:
        return None, False
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None, False
    if not isinstance(data, dict):
        return None, False
    value = data.get("license")
    return (value if isinstance(value, str) else None), True


def _license_paths(root: Path) -> list[Path]:
    """Return LICENSE*, LICENSE.md and COPYING* regular files, sorted by name."""
    found: dict[str, Path] = {}
    for pattern in ("LICENSE*", "COPYING*"):
        for path in root.glob(pattern):
            if path.is_file():
                found[path.name] = path
    return [found[name] for name in sorted(found)]


def audit_repository_license(repo_root: Path) -> LicenseSummary:
    """Audit license files and metadata under ``repo_root``.

    Args:
        repo_root: Directory to inspect. Non-directories yield a summary with
            a "missing" finding rather than raising.

    Returns:
        A deterministic LicenseSummary describing detected and declared ids
        and any mismatches or missing licenses.
    """
    root = Path(repo_root)
    findings: list[str] = []
    if not root.is_dir():
        return LicenseSummary(findings=("repository root is not a directory",))

    files: list[LicenseFile] = []
    for path in _license_paths(root):
        text = _read_text(path)
        spdx = detect_spdx_from_text(text) if text is not None else None
        files.append(LicenseFile(relpath=path.name, spdx_id=spdx))
        if spdx is None:
            findings.append(f"{path.name}: license text not recognized")

    file_ids = tuple(sorted({f.spdx_id for f in files if f.spdx_id is not None}))

    pyproject_raw = _pyproject_license(root / "pyproject.toml")
    pyproject_id = normalize_spdx(pyproject_raw) if pyproject_raw else None
    if pyproject_raw and pyproject_id is None:
        findings.append(f"pyproject.toml: unsupported license '{pyproject_raw}'")

    pkg_raw, pkg_ok = _package_json_license(root / "package.json")
    if (root / "package.json").is_file() and not pkg_ok:
        findings.append("package.json: malformed JSON")
    package_json_id = normalize_spdx(pkg_raw) if pkg_raw else None
    if pkg_raw and package_json_id is None:
        findings.append(f"package.json: unsupported license '{pkg_raw}'")

    declared = {i for i in (pyproject_id, package_json_id) if i is not None}
    if len(declared) > 1:
        findings.append(
            f"metadata mismatch: pyproject.toml={pyproject_id} package.json={package_json_id}"
        )
    if len(file_ids) > 1:
        findings.append(f"LICENSE files disagree: {', '.join(file_ids)}")
    if declared and file_ids and not declared.issubset(set(file_ids)):
        findings.append(
            f"metadata/file mismatch: declared {', '.join(sorted(declared))}"
            f" but LICENSE files are {', '.join(file_ids)}"
        )
    if not files and not declared:
        findings.append("missing license: no LICENSE file or license metadata")
    elif not files:
        findings.append("missing LICENSE file for declared license")

    return LicenseSummary(
        license_files=tuple(files),
        file_ids=file_ids,
        pyproject_id=pyproject_id,
        package_json_id=package_json_id,
        findings=tuple(sorted(set(findings))),
    )


def detect_repo_license(root: Path | str) -> dict:
    """Detect SPDX ids declared or present under ``root``.

    Inspects LICENSE*, COPYING* files plus pyproject.toml and package.json.

    Returns:
        A dict with sorted ``spdx_ids`` (union of all detected ids), the
        per-source ids (``file_ids``, ``pyproject_id``, ``package_json_id``),
        and ``license_files`` as a list of ``{"relpath", "spdx_id"}`` dicts.
    """
    summary = audit_repository_license(Path(root))
    spdx_ids = sorted(
        set(summary.file_ids)
        | {i for i in (summary.pyproject_id, summary.package_json_id) if i is not None}
    )
    return {
        "spdx_ids": spdx_ids,
        "file_ids": list(summary.file_ids),
        "pyproject_id": summary.pyproject_id,
        "package_json_id": summary.package_json_id,
        "license_files": [
            {"relpath": f.relpath, "spdx_id": f.spdx_id} for f in summary.license_files
        ],
    }


def audit_license_compliance(
    root: Path | str,
    *,
    allowed_spdx: tuple[str, ...] | list[str] = DEFAULT_ALLOWED_SPDX,
) -> dict:
    """Audit repository licensing against an allow-list of SPDX ids.

    Args:
        root: Repository root directory.
        allowed_spdx: SPDX ids that are permitted; matched case-insensitively.

    Returns:
        A dict with ``ok`` (bool), ``spdx_ids`` detected, ``disallowed``
        detected ids not in the allow-list, ``missing`` (bool: no license
        detected at all), and sorted unique ``findings`` strings.
    """
    allowed_canon: set[str] = set()
    for value in allowed_spdx:
        canon = normalize_spdx(value)
        allowed_canon.add(canon if canon is not None else value.strip())

    detected = detect_repo_license(root)
    summary = audit_repository_license(Path(root))
    findings: list[str] = list(summary.findings)

    spdx_ids: list[str] = detected["spdx_ids"]
    disallowed = sorted(i for i in spdx_ids if i not in allowed_canon)
    for spdx in disallowed:
        findings.append(f"disallowed license: {spdx}")

    missing = not spdx_ids
    if missing:
        findings.append("missing license: no supported SPDX id detected")

    unique_findings = tuple(sorted(set(findings)))
    return {
        "ok": not unique_findings,
        "spdx_ids": spdx_ids,
        "disallowed": disallowed,
        "missing": missing,
        "findings": list(unique_findings),
    }

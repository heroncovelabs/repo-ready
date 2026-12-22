"""Deterministic report data models.

Reports contain only stable identifiers and repository-relative POSIX paths:
no timestamps, random IDs, host absolute paths, or environment values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

SCHEMA_VERSION = "0.1"

PASS = "PASS"
SKIP = "SKIP"
WARN = "WARN"
FAIL = "FAIL"
SEVERITIES = (PASS, SKIP, WARN, FAIL)


def repo_path(path: str) -> str:
    """Normalize ``path`` to a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    if "\x00" in path:
        raise ValueError(f"path must not contain NUL bytes: {path!r}")
    posix = PurePosixPath(path.replace("\\", "/"))
    windows = PureWindowsPath(path)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


@dataclass(frozen=True)
class Finding:
    id: str
    severity: str
    message: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity: {self.severity!r}")
        object.__setattr__(
            self, "evidence", tuple(sorted({repo_path(p) for p in self.evidence}))
        )

    def sort_key(self) -> tuple[str, tuple[str, ...], str]:
        return (self.id, self.evidence, self.message)


@dataclass(frozen=True)
class RepeatResult:
    command: str
    runs: int
    passed: int
    failed: int

    @property
    def flaky(self) -> bool:
        return self.passed > 0 and self.failed > 0


@dataclass(frozen=True)
class Report:
    projects: tuple[str, ...] = ()
    test_commands: tuple[str, ...] = ()
    findings: tuple[Finding, ...] = ()
    repeat: RepeatResult | None = None
    contract: dict[str, str] | None = None
    schema_version: str = field(default=SCHEMA_VERSION, init=False)
    status: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "projects", tuple(sorted({repo_path(p) for p in self.projects}))
        )
        object.__setattr__(self, "test_commands", tuple(sorted(set(self.test_commands))))
        object.__setattr__(
            self, "findings", tuple(sorted(self.findings, key=Finding.sort_key))
        )
        object.__setattr__(self, "status", _overall_status(self.findings))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _overall_status(findings: tuple[Finding, ...]) -> str:
    severities = {finding.severity for finding in findings}
    for severity in (FAIL, WARN, PASS):
        if severity in severities:
            return severity
    return SKIP if severities else PASS

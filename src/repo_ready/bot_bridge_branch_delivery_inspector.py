"""Inspect a delivered branch against a frozen task contract.

The inspector is pure and deterministic: it never runs Git.  The caller
supplies the delivered branch name, the delivered commit SHA, and the list of
paths changed by the delivery (for example from ``git diff --name-only``).
:func:`inspect_delivery` checks them against a :class:`DeliveryContract` and
returns a :class:`DeliveryReport` listing every finding.

Path rules: allowed entries grant their whole subtree (``src/pkg`` covers
``src/pkg/a.py``); entries may use ``*``, ``?`` and ``[...]`` within one path
segment and a ``**`` segment matching zero or more segments.  An empty allowed
list means no restriction.  Immutable entries always win over allowed ones.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_BRANCH_FORBIDDEN = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]")
_RECURSIVE = "**"


class DeliveryContractError(ValueError):
    """Raised when a contract is malformed."""


@dataclass(frozen=True)
class DeliveryContract:
    """Frozen expectations for a delivery.

    ``branch`` is an exact name; ``branch_prefix`` (optional) requires the
    branch to start with it.  ``base_sha`` and ``expected_head_sha`` are
    optional full lowercase hex SHAs.
    """

    allowed_paths: tuple[str, ...] = ()
    immutable_paths: tuple[str, ...] = ()
    branch: str | None = None
    branch_prefix: str | None = None
    base_sha: str | None = None
    expected_head_sha: str | None = None
    require_changes: bool = True

    def __post_init__(self) -> None:
        for name in ("allowed_paths", "immutable_paths"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise DeliveryContractError(f"{name} must be a sequence of strings")
            object.__setattr__(
                self, name, tuple(sorted({normalize_path(p) for p in value}))
            )
        for name in ("base_sha", "expected_head_sha"):
            value = getattr(self, name)
            if value is not None and not is_valid_sha(value):
                raise DeliveryContractError(f"{name} is not a full lowercase hex SHA")
        for name in ("branch", "branch_prefix"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise DeliveryContractError(f"{name} must be a non-empty string")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DeliveryContract:
        known = {
            "allowed_paths",
            "immutable_paths",
            "branch",
            "branch_prefix",
            "base_sha",
            "expected_head_sha",
            "require_changes",
        }
        unknown = sorted(set(data) - known)
        if unknown:
            raise DeliveryContractError(f"unknown contract keys: {', '.join(unknown)}")
        kwargs = dict(data)
        for key in ("allowed_paths", "immutable_paths"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


@dataclass(frozen=True, order=True)
class Finding:
    """One problem: a stable ``code``, the offending ``subject`` and a message."""

    code: str
    subject: str
    message: str


@dataclass(frozen=True)
class DeliveryReport:
    findings: tuple[Finding, ...]
    changed_paths: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({f.code for f in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "changed_paths": list(self.changed_paths),
            "findings": [
                {"code": f.code, "subject": f.subject, "message": f.message}
                for f in self.findings
            ],
        }


def is_valid_sha(value: object) -> bool:
    """True for a full 40- or 64-character lowercase hex object name."""
    return isinstance(value, str) and _SHA_RE.match(value) is not None


def normalize_path(path: str) -> str:
    """Normalize to a relative POSIX path; reject absolute or escaping paths."""
    if not isinstance(path, str):
        raise DeliveryContractError("path must be a string")
    text = path.strip().replace("\\", "/")
    if not text or "\x00" in text:
        raise DeliveryContractError(f"invalid path: {path!r}")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise DeliveryContractError(f"absolute path not allowed: {path!r}")
    parts: list[str] = []
    for part in text.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise DeliveryContractError(f"path escapes the repository: {path!r}")
        parts.append(part)
    return "/".join(parts) if parts else "."


def branch_problem(name: object) -> str | None:
    """Return why ``name`` is not a valid Git branch name, or ``None``."""
    if not isinstance(name, str) or not name:
        return "branch name is empty"
    if name == "@":
        return "branch name cannot be '@'"
    if _BRANCH_FORBIDDEN.search(name):
        return "branch name contains a forbidden character"
    if name.startswith(("/", "-")) or name.endswith(("/", ".")):
        return "branch name has an invalid leading or trailing character"
    if ".." in name or "//" in name or "@{" in name:
        return "branch name contains a forbidden sequence"
    for part in name.split("/"):
        if part.startswith(".") or part.endswith(".lock"):
            return "branch name has an invalid path component"
    return None


def _segments_match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return True  # entry consumed: the subtree is covered
    head, rest = pattern[0], pattern[1:]
    if head == _RECURSIVE:
        return any(_segments_match(rest, path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _segments_match(rest, path[1:])


def path_matches(entry: str, path: str) -> bool:
    """True if ``path`` is covered by the (normalized) ``entry``."""
    if entry == ".":
        return True
    return _segments_match(tuple(entry.split("/")), tuple(path.split("/")))


def inspect_delivery(
    contract: DeliveryContract,
    branch: str,
    head_sha: str,
    changed_paths: Iterable[str],
) -> DeliveryReport:
    """Check a delivery against ``contract`` and report every finding."""
    findings: list[Finding] = []

    problem = branch_problem(branch)
    if problem:
        findings.append(Finding("branch_invalid", str(branch), problem))
    else:
        if contract.branch is not None and branch != contract.branch:
            findings.append(
                Finding("branch_mismatch", branch, f"expected branch {contract.branch!r}")
            )
        if contract.branch_prefix is not None and not branch.startswith(
            contract.branch_prefix
        ):
            findings.append(
                Finding(
                    "branch_prefix_mismatch",
                    branch,
                    f"branch must start with {contract.branch_prefix!r}",
                )
            )

    if not is_valid_sha(head_sha):
        findings.append(
            Finding("head_sha_invalid", str(head_sha), "head SHA must be full lowercase hex")
        )
    else:
        if contract.expected_head_sha and head_sha != contract.expected_head_sha:
            findings.append(
                Finding(
                    "head_sha_mismatch",
                    head_sha,
                    f"expected head {contract.expected_head_sha}",
                )
            )
        if contract.base_sha and head_sha == contract.base_sha:
            findings.append(
                Finding("head_equals_base", head_sha, "delivery adds no commits over the base")
            )

    normalized: set[str] = set()
    for raw in changed_paths:
        try:
            normalized.add(normalize_path(raw))
        except DeliveryContractError as exc:
            findings.append(Finding("path_invalid", str(raw), str(exc)))
    paths = tuple(sorted(normalized))

    if contract.require_changes and not paths:
        findings.append(Finding("no_changes", "", "delivery changes no paths"))

    for path in paths:
        if any(path_matches(e, path) for e in contract.immutable_paths):
            findings.append(
                Finding("immutable_path_modified", path, "path is immutable under the contract")
            )
        elif contract.allowed_paths and not any(
            path_matches(e, path) for e in contract.allowed_paths
        ):
            findings.append(
                Finding("path_not_allowed", path, "path is outside the allowed paths")
            )

    return DeliveryReport(tuple(sorted(findings)), paths)

"""Export prioritized modernization findings as "Assign to Ormas" GitHub issues.

:func:`export_github_issue_contracts` takes a sequence of finding mappings::

    {
        "id": "deps-001",
        "title": "Replace deprecated imp module",
        "priority": "high",
        "category": "deps",
        "description": "imp was removed in Python 3.12.",
        "target_files": ["src/app/loader.py"],
        "allowed_paths": ["tests/test_loader.py"],
        "verify_command": "pytest -q tests/test_loader.py",
        "acceptance_criteria": ["loader no longer imports imp"],
    }

Only ``title`` and ``target_files`` (a path string or a sequence of them) are
required.  ``priority`` is ``critical``, ``high``, ``medium`` (default) or
``low``; ``rank`` is an optional integer tie-breaker; ``id`` defaults to
``finding-<n>`` from the input position.  ``allowed_paths`` always includes
every target file, ``verify_command`` defaults to :data:`DEFAULT_VERIFY_COMMAND`
and default acceptance criteria are derived from the title and command.

Each finding becomes an :class:`IssueContractDraft` whose ``body`` is GitHub
Issue Markdown with ``## Scope`` and ``## Acceptance criteria`` sections that
:func:`repo_ready.assign_to_ormas_workflow.parse_issue_request` reads back,
and whose :meth:`IssueContractDraft.to_payload` is a JSON-serializable issue
payload carrying the same contract.  Drafts are sorted by priority, rank and
id, so identical input yields identical output regardless of order.

No model or provider names are emitted: only the documented keys are read, so
``model``/``provider`` style keys never reach the output, and prose fields
(title, category, description, acceptance criteria) are scrubbed of known vendor names.
Paths and the verify command are kept verbatim because the delegated job must
run them exactly.  Invalid findings raise :class:`IssueContractError`.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .assign_to_ormas_workflow import DEFAULT_LABEL
from .modernization_certificate_builder import REDACTED, VENDOR_NAMES

__all__ = [
    "DEFAULT_VERIFY_COMMAND",
    "MARKER",
    "PRIORITY_ORDER",
    "IssueContractDraft",
    "IssueContractError",
    "export_github_issue_contracts",
]

MARKER = "<!-- repo-ready:issue-contract -->"
DEFAULT_VERIFY_COMMAND = "pytest -q"
PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_DEFAULT_PRIORITY = "medium"

_VENDOR_RE = re.compile(
    r"(?<![0-9a-z])(?:" + "|".join(re.escape(name) for name in VENDOR_NAMES) + r")(?![0-9a-z])",
    re.IGNORECASE,
)
_LABEL_SAFE_RE = re.compile(r"[^a-z0-9._-]+")


class IssueContractError(ValueError):
    """Raised when a finding cannot be turned into an issue contract."""


@dataclass(frozen=True)
class IssueContractDraft:
    """A GitHub issue ready to be delegated with the "Assign to Ormas" label."""

    finding_id: str
    title: str
    priority: str
    category: str
    labels: tuple[str, ...]
    target_files: tuple[str, ...]
    allowed_paths: tuple[str, ...]
    verify_command: str
    acceptance_criteria: tuple[str, ...]
    body: str

    def to_payload(self) -> dict[str, Any]:
        """Return the JSON-serializable issue payload, including the contract."""
        return {
            "title": self.title,
            "body": self.body,
            "labels": list(self.labels),
            "contract": {
                "finding_id": self.finding_id,
                "priority": self.priority,
                "category": self.category,
                "target_files": list(self.target_files),
                "allowed_paths": list(self.allowed_paths),
                "verify_command": self.verify_command,
                "acceptance_criteria": list(self.acceptance_criteria),
            },
        }

    def to_json(self) -> str:
        """Return :meth:`to_payload` as canonical JSON (sorted keys, indented)."""
        return json.dumps(self.to_payload(), indent=2, sort_keys=True) + "\n"


def export_github_issue_contracts(findings: Sequence[Mapping[str, Any]]) -> list[IssueContractDraft]:
    """Convert ``findings`` into issue drafts ordered by priority, rank and id."""
    if isinstance(findings, (str, bytes)) or not isinstance(findings, Sequence):
        raise IssueContractError("findings must be a sequence of mappings")
    keyed = [_draft(index, finding) for index, finding in enumerate(findings)]
    seen: set[str] = set()
    for _, draft in keyed:
        if draft.finding_id in seen:
            raise IssueContractError(f"duplicate finding id {draft.finding_id!r}")
        seen.add(draft.finding_id)
    return [draft for _, draft in sorted(keyed, key=lambda pair: pair[0])]


def _draft(index: int, finding: object) -> tuple[tuple[int, int, str], IssueContractDraft]:
    where = f"finding #{index}"
    if not isinstance(finding, Mapping):
        raise IssueContractError(f"{where} must be a mapping")
    finding_id = _text(finding.get("id")) or f"finding-{index + 1}"
    where = f"finding {finding_id!r}"
    title = _scrub(_text(finding.get("title")))
    if not title:
        raise IssueContractError(f"{where} needs a non-empty title")

    priority = (_text(finding.get("priority")) or _DEFAULT_PRIORITY).lower()
    if priority not in PRIORITY_ORDER:
        raise IssueContractError(
            f"{where} has unknown priority {priority!r}; expected one of "
            + ", ".join(PRIORITY_ORDER)
        )
    rank = finding.get("rank", 0)
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise IssueContractError(f"{where} rank must be an integer")
    category = _scrub(_text(finding.get("category"))) or "general"

    target_files = _paths(finding.get("target_files"), where, "target_files")
    if not target_files:
        raise IssueContractError(f"{where} needs at least one target file")
    allowed_paths = tuple(
        sorted(set(target_files) | set(_paths(finding.get("allowed_paths"), where, "allowed_paths")))
    )
    verify_command = _text(finding.get("verify_command")) or DEFAULT_VERIFY_COMMAND
    if "\n" in verify_command or "\r" in verify_command:
        raise IssueContractError(f"{where} verify_command must be a single line")

    criteria = _criteria(finding.get("acceptance_criteria"), where)
    if not criteria:
        criteria = (title, f"`{verify_command}` passes")

    labels = (DEFAULT_LABEL, f"priority:{priority}", f"category:{_label_part(category)}")
    description = _scrub(_text(finding.get("description")))
    body = _render_body(
        finding_id,
        priority,
        category,
        description,
        target_files,
        allowed_paths,
        verify_command,
        criteria,
    )
    draft = IssueContractDraft(
        finding_id=finding_id,
        title=title,
        priority=priority,
        category=category,
        labels=labels,
        target_files=target_files,
        allowed_paths=allowed_paths,
        verify_command=verify_command,
        acceptance_criteria=criteria,
        body=body,
    )
    return (PRIORITY_ORDER[priority], rank, finding_id), draft


def _paths(value: object, where: str, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, Sequence):
        raise IssueContractError(f"{where} {field} must be a path or a list of paths")
    paths: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise IssueContractError(f"{where} {field} entries must be non-empty strings")
        path = posixpath.normpath(item.strip().replace("\\", "/"))
        if path.startswith("/") or path == ".." or path.startswith("../") or path == ".":
            raise IssueContractError(f"{where} {field} entry {item!r} must stay inside the repo")
        paths.add(path)
    return tuple(sorted(paths))


def _criteria(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, Sequence):
        raise IssueContractError(f"{where} acceptance_criteria must be a string or a list")
    criteria: list[str] = []
    for item in items:
        text = _scrub(" ".join(_text(item).split()))
        if text and text not in criteria:
            criteria.append(text)
    return tuple(criteria)


def _render_body(
    finding_id: str,
    priority: str,
    category: str,
    description: str,
    target_files: tuple[str, ...],
    allowed_paths: tuple[str, ...],
    verify_command: str,
    criteria: tuple[str, ...],
) -> str:
    lines = [
        MARKER,
        f"**Finding:** `{finding_id}` · **Priority:** {priority} · **Category:** {category}",
        "",
    ]
    if description:
        lines += ["## Summary", "", description, ""]
    lines += ["## Target files", ""]
    lines += [f"- `{path}`" for path in target_files]
    lines += ["", "## Scope", ""]
    lines += [f"- `{path}`" for path in allowed_paths]
    lines += ["", "## Verification", "", "```sh", verify_command, "```", ""]
    lines += ["## Acceptance criteria", ""]
    lines += [f"- [ ] {item}" for item in criteria]
    return "\n".join(lines) + "\n"


def _label_part(text: str) -> str:
    return _LABEL_SAFE_RE.sub("-", text.lower()).strip("-") or "general"


def _scrub(text: str) -> str:
    return _VENDOR_RE.sub(REDACTED, text)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""

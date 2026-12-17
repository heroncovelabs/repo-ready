"""Static readiness and security audit of GitHub Actions workflow files.

Workflows are read as plain text with a small indentation-based scanner, so no
YAML library is needed.  Four rules are checked:

``unpinned-action``
    A remote ``uses:`` reference (action or reusable workflow) that is not
    pinned to a full 40-character commit SHA, e.g. ``actions/checkout@v4`` or
    ``owner/repo@main``.  Local ``./`` references are ignored and ``docker://``
    images must be pinned by ``@sha256:`` digest.
``missing-permissions``
    The workflow has no top-level ``permissions:`` block, so the
    ``GITHUB_TOKEN`` falls back to the repository default scopes.
``pull-request-target``
    A ``pull_request_target`` workflow references the untrusted pull request
    head (``github.event.pull_request.head.*`` or ``github.head_ref``), e.g. to
    check it out or interpolate it into a script, while running with a
    privileged token and secrets.
``missing-timeout``
    A job without ``timeout-minutes:`` (jobs calling a reusable workflow
    cannot set one and are skipped).

Findings are returned sorted by ``(file, line, rule_id, message)``, so output
is deterministic for a given input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

WORKFLOWS_DIR = ".github/workflows"

_KEY_RE = re.compile(
    r"""^(?P<key>"[^"]*"|'[^']*'|[^\s"'#][^:]*?)\s*:(?:\s+(?P<value>.*))?$"""
)
_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+0-9]*$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_UNTRUSTED_HEAD_RE = re.compile(
    r"github\.event\.pull_request\.head\.[A-Za-z_.]+|github\.head_ref"
)


@dataclass(frozen=True, order=True)
class Finding:
    """One lint finding at a 1-based ``line`` of ``file``."""

    file: str
    line: int
    rule_id: str
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "file": self.file,
            "line": self.line,
            "rule_id": self.rule_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class _Entry:
    """A mapping key or bare list item outside of block scalars."""

    lineno: int
    indent: int
    key: str | None
    value: str


def lint_workflow_text(filename: str, content: str) -> list[Finding]:
    """Lint one workflow's ``content``, reporting findings against ``filename``."""
    entries = _parse(content)
    findings: list[Finding] = []

    if not any(e.indent == 0 and e.key == "permissions" for e in entries):
        findings.append(
            Finding(
                filename,
                1,
                "missing-permissions",
                "workflow has no top-level permissions block",
            )
        )

    for entry in entries:
        if entry.key == "uses":
            problem = _unpinned_reason(_unquote(entry.value))
            if problem:
                findings.append(
                    Finding(filename, entry.lineno, "unpinned-action", problem)
                )

    for lineno, job_id, children in _jobs(entries):
        if "timeout-minutes" not in children and "uses" not in children:
            findings.append(
                Finding(
                    filename,
                    lineno,
                    "missing-timeout",
                    f"job {job_id!r} has no timeout-minutes",
                )
            )

    if _has_pull_request_target(entries):
        for lineno, line in enumerate(content.splitlines(), start=1):
            match = _UNTRUSTED_HEAD_RE.search(_strip_comment(line))
            if match:
                findings.append(
                    Finding(
                        filename,
                        lineno,
                        "pull-request-target",
                        f"pull_request_target workflow uses untrusted "
                        f"{match.group(0)}",
                    )
                )

    return sorted(findings)


def lint_workflows_dir(repo_root: str | Path) -> list[Finding]:
    """Lint every ``*.yml``/``*.yaml`` file in ``.github/workflows``.

    File names in findings are repository-relative POSIX paths.  A missing
    workflows directory yields no findings.
    """
    root = Path(repo_root)
    workflows = root / WORKFLOWS_DIR
    if not workflows.is_dir():
        return []
    findings: list[Finding] = []
    for path in sorted(workflows.iterdir()):
        if path.suffix in (".yml", ".yaml") and path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(
                lint_workflow_text(path.relative_to(root).as_posix(), content)
            )
    return sorted(findings)


def _parse(content: str) -> list[_Entry]:
    """Return the key and list-item entries of ``content``, skipping comments
    and the bodies of block scalars such as ``run: |``."""
    entries: list[_Entry] = []
    block_indent: int | None = None
    for lineno, raw in enumerate(content.splitlines(), start=1):
        indent = len(raw) - len(raw.lstrip(" "))
        if block_indent is not None:
            if not raw.strip() or indent > block_indent:
                continue
            block_indent = None
        text = _strip_comment(raw).strip()
        if not text or text in ("---", "..."):
            continue
        while text == "-" or text.startswith("- "):
            stripped = text[1:].lstrip(" ")
            indent += len(text) - len(stripped)
            text = stripped
        match = _KEY_RE.match(text)
        if match:
            value = (match.group("value") or "").strip()
            entries.append(_Entry(lineno, indent, _unquote(match.group("key")), value))
            if _BLOCK_SCALAR_RE.match(value):
                block_indent = indent
        elif text:
            entries.append(_Entry(lineno, indent, None, text))
    return entries


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment that is not inside a quoted string."""
    quote = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _children(entries: list[_Entry], start: int) -> list[int]:
    """Return the indices of the direct children of ``entries[start]``."""
    parent = entries[start].indent
    children: list[int] = []
    child_indent: int | None = None
    for index in range(start + 1, len(entries)):
        indent = entries[index].indent
        if indent <= parent:
            break
        if child_indent is None:
            child_indent = indent
        if indent == child_indent:
            children.append(index)
    return children


def _top_level(entries: list[_Entry], key: str) -> int | None:
    for index, entry in enumerate(entries):
        if entry.indent == 0 and entry.key == key:
            return index
    return None


def _jobs(entries: list[_Entry]) -> list[tuple[int, str, set[str]]]:
    """Return ``(line, job_id, child_keys)`` for each job under ``jobs:``."""
    jobs_index = _top_level(entries, "jobs")
    if jobs_index is None:
        return []
    jobs = []
    for job_index in _children(entries, jobs_index):
        job = entries[job_index]
        if job.key is None:
            continue
        keys = {entries[i].key for i in _children(entries, job_index)}
        jobs.append((job.lineno, job.key, keys))
    return jobs


def _has_pull_request_target(entries: list[_Entry]) -> bool:
    """Whether the ``on:`` triggers (inline, list or mapping form) include
    ``pull_request_target``."""
    on_index = _top_level(entries, "on")
    if on_index is None:
        return False
    triggers = re.findall(r"[\w-]+", entries[on_index].value)
    for index in _children(entries, on_index):
        child = entries[index]
        triggers.append(child.key if child.key else _unquote(child.value))
    return "pull_request_target" in triggers


def _unpinned_reason(ref: str) -> str | None:
    """Explain why a ``uses:`` reference is not pinned, or return None."""
    if ref.startswith("./"):
        return None
    if ref.startswith("docker://"):
        if "@sha256:" in ref:
            return None
        return f"docker image {ref!r} is not pinned by sha256 digest"
    name, sep, version = ref.rpartition("@")
    if not sep:
        return f"action {ref!r} has no ref; pin it to a full commit SHA"
    if _SHA_RE.match(version):
        return None
    return f"action {name!r} uses floating ref {version!r}; pin it to a full commit SHA"

"""Workflow matrix: CI hygiene checks over ``.github/workflows/*.yml``.

Pure standard library.  Workflows are scanned as plain text with a small
indentation-based reader (no YAML dependency).  For every workflow file the
following is reported:

* pinned action SHAs: ``uses:`` references pinned to a full 40-character commit
  SHA; floating refs (``@main``, ``@master``, tags, ...) are listed as unpinned
  and ``@main``/``@master`` additionally produce a warning;
* explicit ``permissions:`` block at the top level;
* ``timeout-minutes:`` guards on every job (jobs calling a reusable workflow
  via ``uses:`` cannot set one and are not counted as missing);
* caching steps (``actions/cache`` or a ``cache:`` input on a setup action).

:func:`check_ci_workflows` returns a JSON-serializable dict.
"""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOWS_DIR = ".github/workflows"

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_KEY_RE = re.compile(r"^(?P<key>\"[^\"]*\"|'[^']*'|[^\s\"'#][^:]*?)\s*:(?:\s+(?P<value>.*))?$")
_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+0-9]*$")
_FLOATING_WARN = ("main", "master")


def _strip_comment(line: str) -> str:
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


def _entries(content: str) -> list[tuple[int, int, str | None, str]]:
    """Return ``(lineno, indent, key, value)`` for mapping keys and list items,
    skipping comments and block-scalar bodies."""
    out: list[tuple[int, int, str | None, str]] = []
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
            out.append((lineno, indent, _unquote(match.group("key")), value))
            if _BLOCK_SCALAR_RE.match(value):
                block_indent = indent
        else:
            out.append((lineno, indent, None, text))
    return out


def _scan_workflow(rel: str, content: str) -> dict[str, object]:
    entries = _entries(content)

    has_permissions = any(i == 0 and k == "permissions" for _, i, k, _ in entries)

    uses_refs: list[tuple[int, str]] = []
    has_cache = False
    for lineno, _indent, key, value in entries:
        if key == "uses":
            uses_refs.append((lineno, _unquote(value)))
            if _unquote(value).split("@", 1)[0].rstrip("/").endswith("actions/cache"):
                has_cache = True
        elif key == "cache":
            has_cache = True

    pinned: list[str] = []
    unpinned: list[str] = []
    warnings: list[str] = []
    for lineno, ref in uses_refs:
        if ref.startswith("./") or ref.startswith("docker://"):
            continue
        name, sep, version = ref.rpartition("@")
        if sep and _SHA_RE.match(version):
            pinned.append(ref)
            continue
        unpinned.append(ref)
        if sep and version in _FLOATING_WARN:
            warnings.append(
                f"{rel}:{lineno}: action {name!r} pinned to floating @{version}; "
                "pin to a full commit SHA"
            )

    jobs = _jobs(entries)
    for job_name, has_timeout, is_reusable in jobs:
        if not has_timeout and not is_reusable:
            warnings.append(f"{rel}: job {job_name!r} has no timeout-minutes guard")

    return {
        "file": rel,
        "has_permissions": has_permissions,
        "pinned_actions": pinned,
        "unpinned_actions": unpinned,
        "jobs": [
            {"name": n, "has_timeout": t, "reusable": r} for n, t, r in jobs
        ],
        "has_cache": has_cache,
        "warnings": warnings,
    }


def _jobs(entries: list[tuple[int, int, str | None, str]]) -> list[tuple[str, bool, bool]]:
    """Return ``(job_name, has_timeout, is_reusable_call)`` for each job."""
    start = None
    for index, (_, indent, key, _) in enumerate(entries):
        if indent == 0 and key == "jobs":
            start = index
            break
    if start is None:
        return []

    jobs: list[tuple[str, bool, bool]] = []
    job_indent: int | None = None
    current: dict[str, object] | None = None
    child_indent: int | None = None
    for _, indent, key, _ in entries[start + 1 :]:
        if indent == 0:
            break
        if job_indent is None:
            job_indent = indent
        if indent == job_indent:
            if key is None:
                continue
            if current is not None:
                jobs.append(_finish(current))
            current = {"name": key, "timeout": False, "reusable": False}
            child_indent = None
            continue
        if current is None or indent < job_indent:
            continue
        if child_indent is None or indent < child_indent:
            child_indent = indent
        if indent == child_indent and key is not None:
            if key == "timeout-minutes":
                current["timeout"] = True
            elif key == "uses":
                current["reusable"] = True
    if current is not None:
        jobs.append(_finish(current))
    return jobs


def _finish(job: dict[str, object]) -> tuple[str, bool, bool]:
    return (str(job["name"]), bool(job["timeout"]), bool(job["reusable"]))


def check_ci_workflows(root: str | Path) -> dict[str, object]:
    """Inspect ``<root>/.github/workflows/*.yml|*.yaml`` and summarise hygiene.

    Returns a dict with ``files`` (per-workflow details), ``warnings`` (sorted
    list of messages), and ``summary`` counters.  A missing workflows
    directory yields empty results.
    """
    base = Path(root)
    wf_dir = base / WORKFLOWS_DIR
    files: list[dict[str, object]] = []
    if wf_dir.is_dir():
        for path in sorted(wf_dir.iterdir()):
            if path.suffix in (".yml", ".yaml") and path.is_file():
                rel = path.relative_to(base).as_posix()
                content = path.read_text(encoding="utf-8", errors="replace")
                files.append(_scan_workflow(rel, content))

    warnings: list[str] = []
    for item in files:
        warnings.extend(item["warnings"])  # type: ignore[arg-type]
        del item["warnings"]
        if not item["has_permissions"]:
            warnings.append(f"{item['file']}: no top-level permissions block")

    jobs_total = sum(len(f["jobs"]) for f in files)  # type: ignore[arg-type]
    jobs_with_timeout = sum(
        1
        for f in files
        for j in f["jobs"]  # type: ignore[union-attr]
        if j["has_timeout"]  # type: ignore[index]
    )
    summary = {
        "files": len(files),
        "actions_pinned": sum(len(f["pinned_actions"]) for f in files),  # type: ignore[arg-type]
        "actions_unpinned": sum(len(f["unpinned_actions"]) for f in files),  # type: ignore[arg-type]
        "files_with_permissions": sum(1 for f in files if f["has_permissions"]),
        "jobs_total": jobs_total,
        "jobs_with_timeout": jobs_with_timeout,
        "files_with_cache": sum(1 for f in files if f["has_cache"]),
    }
    return {
        "files": files,
        "warnings": sorted(warnings),
        "summary": summary,
    }

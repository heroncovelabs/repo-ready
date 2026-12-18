"""Audit a repository's GitHub pull-request and issue templates.

Two kinds of template are inspected:

- the pull-request template at ``.github/PULL_REQUEST_TEMPLATE.md``;
- every Markdown (``.md``) file directly inside ``.github/ISSUE_TEMPLATE/``,
  in sorted name order. Other files there (``config.yml``, YAML issue forms)
  are not Markdown templates and are skipped.

Each template is checked for:

- structure: at least one ATX heading (``#`` to ``######``), and no heading
  without text such as a bare ``##``;
- a structured checklist: at least one task-list item (``- [ ] ...`` or
  ``- [x] ...``), and no item without a label.

YAML front matter at the top of a file, fenced code blocks and HTML comments
are ignored, so commented-out guidance never counts as content. Line numbers
are 1-based and refer to the original file. Only the Python standard library
is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

__all__ = ["ISSUE_TEMPLATE_DIR", "PR_TEMPLATE_PATH", "audit_github_templates"]

PR_TEMPLATE_PATH = ".github/PULL_REQUEST_TEMPLATE.md"
ISSUE_TEMPLATE_DIR = ".github/ISSUE_TEMPLATE"

_FENCE = re.compile(r"^\s*(```|~~~)")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+$")
_CHECKLIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\[[ xX]\](?:\s+(.*))?$")


def _strip_html_comments(text: str) -> str:
    """Remove HTML comments while keeping line numbers stable."""
    return _HTML_COMMENT.sub(lambda match: "\n" * match.group(0).count("\n"), text)


def _content_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(line_number, line)`` outside front matter, fences and comments."""
    lines = _strip_html_comments(text).splitlines()
    start = 0
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                start = index + 1
                break
    fence: str | None = None
    for index in range(start, len(lines)):
        line = lines[index]
        match = _FENCE.match(line)
        if match:
            if fence is None:
                fence = match.group(1)
            elif match.group(1) == fence:
                fence = None
            continue
        if fence is None:
            yield index + 1, line


def _audit_template(root: Path, path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    headings: list[str] = []
    empty_headings: list[int] = []
    checklist_items: list[str] = []
    empty_checklist_items: list[int] = []

    for number, line in _content_lines(text):
        heading = _HEADING.match(line)
        if heading:
            title = _CLOSING_HASHES.sub("", heading.group(2) or "").strip()
            if title:
                headings.append(title)
            else:
                empty_headings.append(number)
            continue
        item = _CHECKLIST_ITEM.match(line)
        if item:
            label = (item.group(1) or "").strip()
            if label:
                checklist_items.append(label)
            else:
                empty_checklist_items.append(number)

    checks = {
        "headings": bool(headings),
        "non_empty_headings": not empty_headings,
        "checklist": bool(checklist_items),
        "non_empty_checklist_items": not empty_checklist_items,
    }
    problems = [name for name, passed in checks.items() if not passed]

    return {
        "path": path.relative_to(root).as_posix(),
        "headings": headings,
        "empty_headings": empty_headings,
        "checklist_items": checklist_items,
        "empty_checklist_items": empty_checklist_items,
        "problems": problems,
        "ok": not problems,
    }


def audit_github_templates(root: str | Path) -> dict:
    """Audit the GitHub PR and issue templates of the repository at ``root``.

    Returns a dict with:

    - ``pull_request_template``: the audit of the PR template, or ``None``
    - ``issue_templates``: audits of the Markdown issue templates, sorted by path
    - ``missing``: ``"pull_request_template"`` and/or ``"issue_templates"`` for
      templates that were not found
    - ``failing``: paths of templates that failed at least one check
    - ``ok``: true when both kinds of template exist and every one passes

    Each template audit has ``path`` (POSIX, relative to ``root``),
    ``headings`` (non-empty heading texts), ``empty_headings`` (line numbers),
    ``checklist_items`` (item labels), ``empty_checklist_items`` (line
    numbers), ``problems`` (names of failed checks, in check order) and ``ok``.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    pr_path = root / PR_TEMPLATE_PATH
    pr_template = _audit_template(root, pr_path) if pr_path.is_file() else None

    issue_dir = root / ISSUE_TEMPLATE_DIR
    issue_paths = sorted(issue_dir.glob("*.md")) if issue_dir.is_dir() else []
    issue_templates = [_audit_template(root, path) for path in issue_paths if path.is_file()]

    missing = []
    if pr_template is None:
        missing.append("pull_request_template")
    if not issue_templates:
        missing.append("issue_templates")

    templates = ([pr_template] if pr_template else []) + issue_templates
    failing = [template["path"] for template in templates if not template["ok"]]

    return {
        "pull_request_template": pr_template,
        "issue_templates": issue_templates,
        "missing": missing,
        "failing": failing,
        "ok": not missing and not failing,
    }

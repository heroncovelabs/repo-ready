"""Turn failed and warned audit checks into an ordered remediation plan.

``build_remediation_plan`` accepts an audit report: either a mapping with a
``checks`` sequence or the sequence itself.  Each check is a mapping shaped
like the input of :mod:`repo_ready.scorecard`::

    {"name": "has-readme", "category": "docs", "status": "fail"}

and may carry optional remediation hints that override the built-in catalog:

- ``impact``: ``high``, ``medium`` or ``low``;
- ``effort``: ``low``, ``medium`` or ``high``;
- ``title``: a short summary of the fix;
- ``message``: why the check did not pass;
- ``commands``: a shell command string or a sequence of them;
- ``config``: a mapping with ``path`` and ``content`` describing a file to add.

Passing checks are ignored and malformed checks are skipped and counted.  Each
remaining check becomes a card with a copy-pasteable ``shell`` block.  Cards
are sorted by impact (high first), then effort (low first), then failures
before warnings, then category and name, so identical input always yields an
identical plan regardless of input order.
"""

from __future__ import annotations

import posixpath
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CATALOG", "build_remediation_plan"]

IMPACT_ORDER = {"high": 0, "medium": 1, "low": 2}
EFFORT_ORDER = {"low": 0, "medium": 1, "high": 2}
_STATUS_ORDER = {"fail": 0, "warn": 1}
_DEFAULT_IMPACT = {"fail": "high", "warn": "medium"}
_DEFAULT_EFFORT = "medium"
_DEFAULT_CATEGORY = "general"

# Built-in remediation templates keyed by lower-cased check name.
CATALOG: dict[str, dict[str, Any]] = {
    "has-readme": {
        "title": "Add a README describing installation and usage",
        "impact": "medium",
        "effort": "low",
        "config": {
            "path": "README.md",
            "content": "# Project\n\n## Installation\n\n## Usage\n",
        },
    },
    "has-gitignore": {
        "title": "Ignore build artifacts and virtual environments",
        "impact": "medium",
        "effort": "low",
        "commands": ["printf '%s\\n' '__pycache__/' '*.pyc' '.venv/' 'dist/' >> .gitignore"],
    },
    "has-lockfile": {
        "title": "Pin dependencies in a lock file",
        "impact": "high",
        "effort": "low",
        "commands": ["python -m pip freeze > requirements.lock"],
    },
    "has-precommit": {
        "title": "Install pre-commit hooks",
        "impact": "low",
        "effort": "medium",
        "commands": ["python -m pip install pre-commit", "pre-commit install"],
        "config": {
            "path": ".pre-commit-config.yaml",
            "content": (
                "repos:\n"
                "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
                "    rev: v4.6.0\n"
                "    hooks:\n"
                "      - id: trailing-whitespace\n"
                "      - id: end-of-file-fixer\n"
            ),
        },
    },
    "has-security-policy": {
        "title": "Document how to report vulnerabilities",
        "impact": "medium",
        "effort": "low",
        "config": {
            "path": "SECURITY.md",
            "content": "# Security Policy\n\n## Reporting a Vulnerability\n",
        },
    },
    "has-ci": {
        "title": "Run the test suite in continuous integration",
        "impact": "high",
        "effort": "medium",
        "config": {
            "path": ".github/workflows/ci.yml",
            "content": (
                "name: ci\n"
                "on: [push, pull_request]\n"
                "jobs:\n"
                "  test:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - uses: actions/setup-python@v5\n"
                "      - run: python -m pip install -e . pytest\n"
                "      - run: python -m pytest -q\n"
            ),
        },
    },
}


def build_remediation_plan(audit_report: Any) -> dict[str, Any]:
    """Return a remediation plan for every failed or warned check.

    The plan holds ``cards`` (ranked from 1), ``counts`` of cards per status,
    ``total`` cards and ``skipped`` (malformed checks).  Each card has
    ``rank``, ``check``, ``category``, ``status``, ``impact``, ``effort``,
    ``title``, ``message``, ``commands``, ``config``, ``shell`` (commands and
    config joined into one pasteable block) and ``manual`` (true when no
    automated fix is known).

    Raises ``TypeError`` when ``audit_report`` is neither a mapping with a
    ``checks`` sequence nor a sequence of checks.
    """
    checks = _checks(audit_report)
    cards = []
    skipped = 0
    for check in checks:
        if isinstance(check, Mapping) and _status(check) == "pass":
            continue
        card = _card(check)
        if card is None:
            skipped += 1
        else:
            cards.append(card)

    cards.sort(
        key=lambda card: (
            IMPACT_ORDER[card["impact"]],
            EFFORT_ORDER[card["effort"]],
            _STATUS_ORDER[card["status"]],
            card["category"],
            card["check"],
        )
    )
    for rank, card in enumerate(cards, start=1):
        card["rank"] = rank

    counts = {status: sum(card["status"] == status for card in cards) for status in _STATUS_ORDER}
    return {
        "cards": cards,
        "counts": counts,
        "total": len(cards),
        "skipped": skipped,
    }


def _checks(audit_report: Any) -> Sequence[Any]:
    if isinstance(audit_report, Mapping):
        audit_report = audit_report.get("checks")
    if isinstance(audit_report, (str, bytes)) or not isinstance(audit_report, Sequence):
        raise TypeError("audit_report must be a sequence of checks or a mapping with 'checks'")
    return audit_report


def _status(check: Mapping[str, Any]) -> str | None:
    status = check.get("status")
    if not isinstance(status, str):
        return None
    return status.strip().lower()


def _card(check: Any) -> dict[str, Any] | None:
    """Build an unranked card for a warn/fail check, or ``None`` if malformed."""
    if not isinstance(check, Mapping):
        return None
    name = check.get("name")
    status = _status(check)
    if not isinstance(name, str) or not name.strip() or status not in _STATUS_ORDER:
        return None
    name = name.strip()
    template = CATALOG.get(name.lower(), {})

    category = _text(check, "category") or _DEFAULT_CATEGORY
    impact = _choice(check, template, "impact", IMPACT_ORDER, _DEFAULT_IMPACT[status])
    effort = _choice(check, template, "effort", EFFORT_ORDER, _DEFAULT_EFFORT)
    title = _text(check, "title") or template.get("title") or f"Resolve {name}"
    commands = _commands(check.get("commands"))
    if commands is None:
        commands = list(template.get("commands", []))
    config = _config(check.get("config"))
    if config is None and "config" in template:
        config = dict(template["config"])

    return {
        "rank": 0,
        "check": name,
        "category": category,
        "status": status,
        "impact": impact,
        "effort": effort,
        "title": title,
        "message": _text(check, "message"),
        "commands": commands,
        "config": config,
        "shell": _shell(commands, config),
        "manual": not commands and config is None,
    }


def _text(check: Mapping[str, Any], key: str) -> str:
    value = check.get(key)
    return value.strip() if isinstance(value, str) else ""


def _choice(
    check: Mapping[str, Any],
    template: Mapping[str, Any],
    key: str,
    allowed: Mapping[str, int],
    default: str,
) -> str:
    """Return the check's valid ``key`` value, else the template's, else ``default``."""
    value = _text(check, key).lower()
    if value in allowed:
        return value
    return template.get(key, default)


def _commands(value: Any) -> list[str] | None:
    """Normalize explicit commands; ``None`` means the check gave none usable."""
    if isinstance(value, str):
        value = [value]
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        commands = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if commands:
            return commands
    return None


def _config(value: Any) -> dict[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    path = value.get("path")
    content = value.get("content")
    if not isinstance(path, str) or not path.strip() or not isinstance(content, str):
        return None
    return {"path": path.strip(), "content": content}


def _shell(commands: list[str], config: dict[str, str] | None) -> str:
    """Join commands and a quoted heredoc that writes ``config`` into one block."""
    lines = list(commands)
    if config is not None:
        path = config["path"]
        content = config["content"]
        if content and not content.endswith("\n"):
            content += "\n"
        delimiter = "REPO_READY_EOF"
        while delimiter in content.splitlines():
            delimiter += "_"
        directory = posixpath.dirname(path)
        if directory and directory != "/":
            lines.append(f"mkdir -p {shlex.quote(directory)}")
        lines.append(f"cat > {shlex.quote(path)} <<'{delimiter}'\n{content}{delimiter}")
    return "\n".join(lines)

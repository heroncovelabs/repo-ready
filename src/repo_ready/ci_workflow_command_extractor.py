"""Extract deterministic pytest and lint commands from GitHub workflow text.

:func:`extractWorkflowCommands` scans the text of one workflow file for
``run:`` steps (inline values and ``|`` / ``>`` block scalars), splits them
into individual shell commands and keeps those that can serve as frozen
Graded regression checks on a public repo or a private repo:

- ``pytest``: ``pytest``, ``python -m pytest`` and ``py.test`` invocations;
- ``lint``: ``ruff``, ``flake8``, ``pylint``, ``mypy``, ``black --check`` and
  ``isort --check`` style invocations.

Commands are skipped when their result could vary between runs: ``${{ }}``
expressions, shell variables or substitutions, pipes, redirects, ``||``
fallbacks and background jobs. Package installs and other non-check commands
are ignored. YAML is scanned line by line rather than parsed, so anchors and
flow scalars are not supported. Only the Python standard library is used and
results are ordered by line and command, so output is fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["KINDS", "WorkflowCommand", "extractWorkflowCommands", "frozenCheckCommands"]

KINDS = ("pytest", "lint")

_RUN_KEY = re.compile(r"^(?P<indent>\s*)(?:-\s+)?run\s*:\s*(?P<value>.*)$")
_BLOCK_HEADER = re.compile(r"^[|>][+-]?\d*$")
_LINT_TOOLS = frozenset({"ruff", "flake8", "pylint", "mypy"})
_CHECK_ONLY_TOOLS = {"black": ("--check", "--diff"), "isort": ("--check", "--check-only", "--diff")}
_NONDETERMINISTIC = re.compile(r"\$|`|\|\||\||>|<|&(?!&)|\bsudo\b")
_SEPARATOR = re.compile(r"&&|;")


@dataclass(frozen=True)
class WorkflowCommand:
    """One extracted command: ``line`` is the 1-based line of the ``run:`` entry."""

    line: int
    kind: str
    command: str

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary form."""
        return asdict(self)


def _strip_comment(text: str) -> str:
    in_single = in_double = False
    for index, char in enumerate(text):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double and (index == 0 or text[index - 1].isspace()):
            return text[:index].rstrip()
    return text.rstrip()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _split_commands(script: str) -> list[str]:
    parts: list[str] = []
    for raw in script.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts.extend(_SEPARATOR.split(line))
    return [part.strip() for part in parts if part.strip()]


def _classify(command: str) -> str | None:
    if _NONDETERMINISTIC.search(command) or "${{" in command:
        return None
    tokens = command.split()
    while tokens and re.fullmatch(r"[A-Za-z_]\w*=\S*", tokens[0]):
        tokens = tokens[1:]
    if not tokens:
        return None
    first = tokens[0]
    if first in ("python", "python3") or re.fullmatch(r"python3?\.\d+", first):
        if len(tokens) >= 3 and tokens[1] == "-m":
            first, tokens = tokens[2], tokens[2:]
        else:
            return None
    if first in ("pytest", "py.test"):
        return "pytest"
    if first in _LINT_TOOLS:
        return "lint"
    if first in _CHECK_ONLY_TOOLS and any(t in _CHECK_ONLY_TOOLS[first] for t in tokens[1:]):
        return "lint"
    return None


def extractWorkflowCommands(text: str) -> list[WorkflowCommand]:
    """Return deterministic pytest/lint commands found in workflow ``text``.

    Raises ``TypeError`` if ``text`` is not a string. Duplicates are removed
    (first occurrence wins) and results are ordered by line, then position.
    """
    if not isinstance(text, str):
        raise TypeError("workflow text must be a string")
    lines = text.splitlines()
    found: list[WorkflowCommand] = []
    seen: set[str] = set()
    index = 0
    while index < len(lines):
        match = _RUN_KEY.match(lines[index])
        if not match:
            index += 1
            continue
        line_no = index + 1
        value = _strip_comment(match.group("value").strip())
        indent = len(match.group("indent")) + (2 if lines[index].lstrip().startswith("-") else 0)
        index += 1
        if _BLOCK_HEADER.match(value):
            body: list[str] = []
            while index < len(lines):
                current = lines[index]
                if current.strip() and len(current) - len(current.lstrip()) < indent + 1:
                    break
                body.append(current)
                index += 1
            if value.startswith(">"):
                script = " ".join(part.strip() for part in body if part.strip())
            else:
                script = re.sub(r"\s*\\\s*\n\s*", " ", "\n".join(body))
        else:
            script = _unquote(value)
        for command in _split_commands(script):
            kind = _classify(command)
            if kind is not None and command not in seen:
                seen.add(command)
                found.append(WorkflowCommand(line_no, kind, command))
    return found


def frozenCheckCommands(text: str, kind: str | None = None) -> list[str]:
    """Return command strings usable as frozen regression checks.

    ``kind`` optionally restricts the result to one of :data:`KINDS`.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"unknown kind: {kind!r}")
    return [c.command for c in extractWorkflowCommands(text) if kind is None or c.kind == kind]

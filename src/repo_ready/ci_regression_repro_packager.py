"""Package a CI regression as reproduction steps for an external maintainer.

Pure standard library.  :func:`build_repro_package` turns a regression
description, the 40- or 64-character lowercase hex commit it was observed on
and the failing test ids into a :class:`ReproPackage`.  The package holds
three :class:`ReproStep` commands, always in this order:

1. check out the base commit (expected exit ``0``),
2. install the project and its dependencies (expected exit ``0``),
3. run the test command (expected exit ``1``, the regression's failure).

The test command invokes the chosen runner with the failing tests sorted and
de-duplicated, each shell-quoted, so the same inputs always produce the same
package.  :func:`render_repro_markdown` renders a package as Markdown with
one numbered section and fenced ``bash`` block per step.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ReproPackage",
    "ReproStep",
    "build_repro_package",
    "render_repro_markdown",
]

_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")

INSTALL_COMMAND = "python -m pip install -e ."


@dataclass(frozen=True)
class ReproStep:
    """One shell command and the exit code it should finish with."""

    command: str
    expected_exit: int


@dataclass(frozen=True)
class ReproPackage:
    """Everything a maintainer needs to reproduce a CI regression."""

    regression: str
    base_commit: str
    steps: tuple[ReproStep, ...]
    test_command: str


def build_repro_package(
    regression: str,
    base_commit: str,
    failing_tests: Iterable[str],
    runner: str = "pytest",
) -> ReproPackage:
    """Build a deterministic reproduction package for ``regression``.

    Raises :class:`ValueError` when ``regression`` or ``runner`` is blank,
    ``base_commit`` is not 40 or 64 lowercase hex characters, or
    ``failing_tests`` is empty or contains a blank test id.
    """
    regression = regression.strip()
    if not regression:
        raise ValueError("regression must be a non-empty description")
    if not _COMMIT_RE.fullmatch(base_commit):
        raise ValueError(
            f"base_commit must be 40 or 64 lowercase hex characters: {base_commit!r}"
        )
    runner = runner.strip()
    if not runner:
        raise ValueError("runner must be a non-empty command")
    if isinstance(failing_tests, str):
        raise ValueError("failing_tests must be a collection of test ids, not a string")
    tests = sorted(set(failing_tests))
    if not tests:
        raise ValueError("failing_tests must not be empty")
    if any(not test.strip() for test in tests):
        raise ValueError("failing_tests must not contain blank test ids")

    test_command = " ".join([runner, *(shlex.quote(test) for test in tests)])
    steps = (
        ReproStep(f"git checkout {base_commit}", 0),
        ReproStep(INSTALL_COMMAND, 0),
        ReproStep(test_command, 1),
    )
    return ReproPackage(regression, base_commit, steps, test_command)


def render_repro_markdown(package: ReproPackage) -> str:
    """Render ``package`` as Markdown with numbered, fenced ``bash`` steps."""
    lines = [
        f"# Regression reproduction: {package.regression}",
        "",
        f"Base commit: `{package.base_commit}`",
        "",
        "## Steps",
    ]
    for number, step in enumerate(package.steps, start=1):
        lines += [
            "",
            f"{number}. Expected exit code: {step.expected_exit}",
            "",
            "```bash",
            step.command,
            "```",
        ]
    return "\n".join(lines) + "\n"

"""Opt-in isolated repeat execution with output normalization.

Each run executes the command inside a fresh temporary copy of the repository
with a dedicated temporary directory exposed through TMPDIR/TEMP/TMP. The
source tree is never modified. Reports carry only the command, the run count,
per-run exit statuses, per-run normalized SHA-256 digests and findings: never
raw output nor environment values.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from repo_ready.models import FAIL, PASS, WARN, Finding

COPY_ROOT_PLACEHOLDER = "<REPO>"
TEMP_DIR_PLACEHOLDER = "<TMPDIR>"
DURATION_PLACEHOLDER = "<DURATION>"

# Test-runner duration strings such as "in 0.42s", "Time: 1.23 s", "123ms".
_DURATION_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:ms|s)(?![A-Za-z0-9_])")


class RepeatStartError(RuntimeError):
    """The command could not be started at all (not a repository failure)."""


@dataclass(frozen=True)
class RepeatReport:
    command: str
    runs: int
    exit_codes: tuple[int, ...]
    output_digests: tuple[str, ...]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "runs": self.runs,
            "exit_codes": list(self.exit_codes),
            "output_digests": list(self.output_digests),
            "findings": [
                {"id": f.id, "severity": f.severity, "message": f.message}
                for f in self.findings
            ],
        }


def normalize_output(text: str, replacements: Sequence[tuple[str, str]] = ()) -> str:
    """Normalize combined output so that equivalent runs hash identically."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for old, new in sorted(replacements, key=lambda pair: len(pair[0]), reverse=True):
        if old:
            text = text.replace(old, new)
    text = _DURATION_RE.sub(DURATION_PLACEHOLDER, text)
    return "\n".join(line.rstrip() for line in text.split("\n"))


def digest_output(text: str, replacements: Sequence[tuple[str, str]] = ()) -> str:
    """Return the SHA-256 hex digest of the normalized output."""
    normalized = normalize_output(text, replacements)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def classify(exit_codes: Sequence[int], digests: Sequence[str]) -> tuple[Finding, ...]:
    """Deterministically classify repeated runs into findings."""
    findings: list[Finding] = []
    if any(code != 0 for code in exit_codes):
        findings.append(
            Finding("repeat.tests_failed", FAIL, "at least one repeated run exited nonzero")
        )
    if len(set(exit_codes)) > 1:
        findings.append(
            Finding(
                "repeat.nondeterministic_status",
                FAIL,
                "repeated runs returned differing exit statuses",
            )
        )
    if len(set(digests)) > 1:
        findings.append(
            Finding(
                "repeat.nondeterministic_output",
                WARN,
                "repeated runs produced differing normalized output",
            )
        )
    if all(code == 0 for code in exit_codes) and len(set(digests)) == 1:
        findings.append(
            Finding(
                "repeat.consistency_observed",
                PASS,
                "all runs exited zero with matching normalized output; "
                "this observes consistency for these runs only and does not prove determinism",
            )
        )
    return tuple(findings)


def _ignore_factory(excluded_roots: Sequence[Path]):
    resolved_excluded = [p.resolve() for p in excluded_roots]

    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = set()
        for name in names:
            if name == ".git":
                skipped.add(name)
                continue
            full = Path(directory, name).resolve()
            for root in resolved_excluded:
                if full == root or root in full.parents:
                    skipped.add(name)
                    break
        return skipped

    return ignore


def run_repeat(
    argv: Sequence[str],
    source_dir: str | os.PathLike[str],
    runs: int = 2,
    *,
    timeout: float | None = None,
) -> RepeatReport:
    """Run ``argv`` ``runs`` times, each in a fresh isolated copy of ``source_dir``.

    Raises ``ValueError`` when ``runs`` is below 2 and ``RepeatStartError`` when
    the command cannot be started.
    """
    if runs < 2:
        raise ValueError(f"runs must be at least 2, got {runs}")
    if isinstance(argv, (str, bytes)) or not all(isinstance(a, str) for a in argv):
        raise TypeError("argv must be a sequence of strings")
    if not argv:
        raise ValueError("argv must not be empty")

    source = Path(source_dir).resolve()
    exit_codes: list[int] = []
    digests: list[str] = []
    for _ in range(runs):
        with tempfile.TemporaryDirectory(prefix="repo-ready-repeat-") as base_str:
            base = Path(base_str)
            copy_root = base / "repo"
            temp_dir = base / "tmp"
            temp_dir.mkdir()
            # Exclude the runner's own temporary directories if they live in the tree.
            shutil.copytree(
                source,
                copy_root,
                symlinks=True,
                ignore=_ignore_factory([base]),
            )
            env = dict(os.environ)
            for key in ("TMPDIR", "TEMP", "TMP"):
                env[key] = str(temp_dir)
            try:
                completed = subprocess.run(
                    list(argv),
                    cwd=copy_root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
            except (OSError, ValueError) as exc:
                raise RepeatStartError(f"could not start command: {type(exc).__name__}") from None
            output = completed.stdout.decode("utf-8", errors="replace")
            replacements = [
                (str(copy_root), COPY_ROOT_PLACEHOLDER),
                (str(copy_root.resolve()), COPY_ROOT_PLACEHOLDER),
                (str(temp_dir), TEMP_DIR_PLACEHOLDER),
                (str(temp_dir.resolve()), TEMP_DIR_PLACEHOLDER),
            ]
            exit_codes.append(completed.returncode)
            digests.append(digest_output(output, replacements))

    findings = classify(exit_codes, digests)
    return RepeatReport(
        command=" ".join(argv),
        runs=runs,
        exit_codes=tuple(exit_codes),
        output_digests=tuple(digests),
        findings=findings,
    )

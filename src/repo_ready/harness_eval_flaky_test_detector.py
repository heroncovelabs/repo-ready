"""Identify nondeterministic tests from repeated run outcome matrices.

An outcome matrix is a sequence of runs of the same test suite at the same
revision; each run maps a test id to one outcome:

- ``pass``: the test passed;
- ``fail``: the test failed an assertion;
- ``error``: the test errored (setup, teardown or an unexpected exception);
- ``skip``: the test did not run and carries no signal.

``detect_flaky_tests`` classifies every test seen in the matrix:

- ``flaky``: at least one ``pass`` and at least one ``fail``/``error``;
- ``stable_pass``: every observed outcome is ``pass``;
- ``stable_fail``: every observed outcome is ``fail`` or ``error``;
- ``insufficient_data``: fewer than ``min_runs`` non-skip observations.

Tests that are missing from a run or skipped in it are simply not observed in
that run. Results are sorted by status priority, then by flip count and test
id, so the same matrix always yields the same report. ``render_markdown``
formats a report for a public repo or private repo PR comment, signed by
The Ormas team.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

PASS = "pass"
FAIL = "fail"
ERROR = "error"
SKIP = "skip"
OUTCOMES: frozenset[str] = frozenset({PASS, FAIL, ERROR, SKIP})
FAILING_OUTCOMES: frozenset[str] = frozenset({FAIL, ERROR})

FLAKY = "flaky"
STABLE_FAIL = "stable_fail"
INSUFFICIENT_DATA = "insufficient_data"
STABLE_PASS = "stable_pass"
# Report order: the most actionable statuses come first.
STATUS_ORDER: tuple[str, ...] = (FLAKY, STABLE_FAIL, INSUFFICIENT_DATA, STABLE_PASS)

REPO_KINDS: frozenset[str] = frozenset({"public repo", "private repo"})
DEFAULT_MIN_RUNS = 2
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class TestVerdict:
    """Classification of a single test across all runs of the matrix."""

    __test__ = False  # Not a pytest test class despite the name.

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int

    @property
    def observed(self) -> int:
        """Number of runs in which the test produced a pass or failure."""
        return self.passes + self.failures

    @property
    def failure_rate(self) -> float:
        """Fraction of observed runs that failed, or 0.0 if never observed."""
        return self.failures / self.observed if self.observed else 0.0


@dataclass(frozen=True)
class FlakyReport:
    """Verdicts for every test in an outcome matrix."""

    run_count: int
    min_runs: int
    verdicts: tuple[TestVerdict, ...]

    def by_status(self, status: str) -> tuple[TestVerdict, ...]:
        """Return the verdicts with the given status, in report order."""
        if status not in STATUS_ORDER:
            raise ValueError(f"unknown status: {status!r}")
        return tuple(v for v in self.verdicts if v.status == status)

    @property
    def flaky_test_ids(self) -> tuple[str, ...]:
        """Ids of the tests classified as flaky, in report order."""
        return tuple(v.test_id for v in self.by_status(FLAKY))

    @property
    def has_flaky(self) -> bool:
        """Whether at least one test was classified as flaky."""
        return any(v.status == FLAKY for v in self.verdicts)


def _normalize_outcome(value: object, run_index: int, test_id: str) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"run {run_index}: outcome for {test_id!r} must be a string, "
            f"got {type(value).__name__}"
        )
    outcome = value.strip().lower()
    if outcome not in OUTCOMES:
        raise ValueError(
            f"run {run_index}: unknown outcome {value!r} for {test_id!r}; "
            f"expected one of {sorted(OUTCOMES)}"
        )
    return outcome


def _validate_runs(runs: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of mappings")
    if not runs:
        raise ValueError("runs must contain at least one run")
    history: dict[str, list[str]] = {}
    for run_index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise TypeError(f"run {run_index} must be a mapping of test id to outcome")
        for test_id, value in run.items():
            if not isinstance(test_id, str):
                raise TypeError(f"run {run_index}: test ids must be strings")
            if not test_id.strip():
                raise ValueError(f"run {run_index}: test ids must be non-empty")
            outcome = _normalize_outcome(value, run_index, test_id)
            history.setdefault(test_id, []).append(outcome)
    if not history:
        raise ValueError("runs contain no test outcomes")
    return history


def _count_flips(outcomes: Sequence[str]) -> int:
    """Count pass/failure transitions between consecutive non-skip outcomes."""
    signal = [outcome == PASS for outcome in outcomes if outcome != SKIP]
    return sum(1 for prev, cur in zip(signal, signal[1:]) if prev != cur)


def _classify(test_id: str, outcomes: Sequence[str], min_runs: int) -> TestVerdict:
    passes = sum(1 for o in outcomes if o == PASS)
    failures = sum(1 for o in outcomes if o in FAILING_OUTCOMES)
    skips = sum(1 for o in outcomes if o == SKIP)
    if passes and failures:
        status = FLAKY
    elif passes + failures < min_runs:
        status = INSUFFICIENT_DATA
    elif failures:
        status = STABLE_FAIL
    else:
        status = STABLE_PASS
    return TestVerdict(
        test_id=test_id,
        status=status,
        outcomes=tuple(outcomes),
        passes=passes,
        failures=failures,
        skips=skips,
        flips=_count_flips(outcomes),
    )


def detect_flaky_tests(
    runs: Sequence[Mapping[str, str]], *, min_runs: int = DEFAULT_MIN_RUNS
) -> FlakyReport:
    """Classify every test in ``runs`` as flaky, stable or under-observed.

    ``runs`` is ordered oldest first. Outcomes are case-insensitive and
    surrounding whitespace is ignored. A test that both passes and fails is
    flaky regardless of ``min_runs``; otherwise it needs at least ``min_runs``
    non-skip observations to be called stable.

    Raises ``TypeError`` for malformed containers or values and ``ValueError``
    for empty input, blank test ids, unknown outcomes or ``min_runs`` < 1.
    """
    if isinstance(min_runs, bool) or not isinstance(min_runs, int):
        raise TypeError("min_runs must be an integer")
    if min_runs < 1:
        raise ValueError("min_runs must be at least 1")
    history = _validate_runs(runs)
    verdicts = [_classify(test_id, outcomes, min_runs) for test_id, outcomes in history.items()]
    verdicts.sort(key=lambda v: (STATUS_ORDER.index(v.status), -v.flips, v.test_id))
    return FlakyReport(run_count=len(runs), min_runs=min_runs, verdicts=tuple(verdicts))


def render_markdown(report: FlakyReport, *, repo_kind: str = "public repo") -> str:
    """Render ``report`` as a Markdown summary for a public repo or private repo."""
    if repo_kind not in REPO_KINDS:
        raise ValueError(f"repo_kind must be one of {sorted(REPO_KINDS)}")
    counts = {status: len(report.by_status(status)) for status in STATUS_ORDER}
    lines = [
        "## Flaky test report",
        "",
        f"Graded analysis of {report.run_count} runs in this {repo_kind} "
        f"(minimum {report.min_runs} observed runs per stable verdict).",
        "",
        "| Status | Tests |",
        "| --- | --- |",
    ]
    lines.extend(f"| {status} | {counts[status]} |" for status in STATUS_ORDER)
    lines.append("")
    flaky = report.by_status(FLAKY)
    if flaky:
        lines.extend(["| Flaky test | Failure rate | Flips | Outcomes |", "| --- | --- | --- | --- |"])
        for verdict in flaky:
            lines.append(
                f"| `{verdict.test_id}` | {verdict.failure_rate:.0%} | {verdict.flips} "
                f"| {' '.join(verdict.outcomes)} |"
            )
    else:
        lines.append("No flaky tests detected.")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"

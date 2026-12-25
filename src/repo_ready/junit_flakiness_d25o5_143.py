"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
for every test identifier the outcomes across runs are aggregated into exact
pass/fail/skip counts, a pass rate and a duration p95.  Each test is then
classified as one of:

* ``stable_pass``  - every observed run passed.
* ``stable_fail``  - every observed run failed.
* ``flaky``        - both passed and failed runs occur and the test is not
  newly regressed.
* ``newly_regressed`` - the latest decisive run failed, every earlier decisive
  run passed, and there is at least one earlier pass (a pass-to-fail
  transition with no earlier failure).

Runs in which a test is skipped are excluded from the pass rate and from the
classification; a test with no passed or failed observation is reported as
``skipped``.

XML parsing reuses :func:`repo_ready.junit_parser.parse_junit_xml`, so DOCTYPE
and ENTITY payloads are rejected fail-closed before parsing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

# parse_junit_xml does not expose durations, so they are read from the same
# document (already validated for DOCTYPE by that call) in _case_durations.


@dataclass(frozen=True)
class RunObservation:
    """One test's outcome and duration (seconds) in a single CI run."""

    __test__ = False  # not a pytest test class

    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run history of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    classification: str
    observations: tuple[RunObservation, ...]

    @property
    def runs_observed(self) -> int:
        """Number of runs in which this test appeared."""
        return self.passed + self.failed + self.skipped

    @property
    def flakiness(self) -> float:
        """Score in [0, 1] of how evenly decisive runs split between pass and fail.

        Equal to ``2 * min(passed, failed) / (passed + failed)`` over decisive
        runs, so a 50/50 split scores 1.0 and a stable test scores 0.0.  Zero
        when there is no decisive run.
        """
        decisive = self.passed + self.failed
        if decisive == 0:
            return 0.0
        return 2 * min(self.passed, self.failed) / decisive


@dataclass(frozen=True)
class FlakinessReport:
    """The classification of every test seen across an ordered list of runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]

    def by_classification(self, classification: str) -> tuple[TestHistory, ...]:
        """Return the tests with the given classification, in report order."""
        return tuple(t for t in self.tests if t.classification == classification)


def _validate_runs(runs: Sequence[str]) -> None:
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    for index, run in enumerate(runs):
        if not isinstance(run, str):
            raise TypeError(f"run {index} must be a str")


def _case_durations(xml_text: str) -> tuple[float, ...]:
    """Return the ``time`` attribute of every ``<testcase>``, in report order.

    Must be called only after :func:`parse_junit_xml` accepted ``xml_text``.
    A missing or empty ``time`` counts as 0.0.  A value that is not a finite,
    non-negative number raises ``ValueError``.
    """
    import xml.etree.ElementTree as ET

    from repo_ready.junit_parser import _local_name

    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return ()
    root = ET.fromstring(text)
    durations: list[float] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        raw = (element.get("time") or "").strip()
        if not raw:
            durations.append(0.0)
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError("testcase time must be a number") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError("testcase time must be a finite, non-negative number")
        durations.append(value)
    return tuple(durations)


def parse_run(xml_text: str) -> tuple[RunObservation, ...]:
    """Parse one JUnit XML run into per-case observations in report order.

    The returned tuple has one entry per ``<testcase>``; each entry holds the
    case's status and duration.  Identifiers are not returned here; use
    :func:`parse_run_outcomes` to pair them.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY payloads, malformed XML, or a bad
            ``time`` attribute.
    """
    return parse_run_outcomes(xml_text)[1]


def parse_run_outcomes(
    xml_text: str,
) -> tuple[tuple[str, ...], tuple[RunObservation, ...]]:
    """Return ``(identifiers, observations)`` for one run, aligned by index."""
    summary = parse_junit_xml(xml_text)
    durations = _case_durations(xml_text)
    if len(durations) != len(summary.cases):
        raise ValueError("internal error: testcase count mismatch")
    identifiers = tuple(case.identifier for case in summary.cases)
    observations = tuple(
        RunObservation(status=case.status, duration=duration)
        for case, duration in zip(summary.cases, durations)
    )
    return identifiers, observations


def duration_p95(durations: Iterable[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``durations``.

    For ``n`` sorted values the result is the value at 1-based rank
    ``ceil(0.95 * n)``.  Returns ``None`` for an empty input.
    """
    ordered = sorted(durations)
    if not ordered:
        return None
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its ordered statuses (oldest first).

    Skipped observations are ignored.  See the module docstring for rules.
    """
    decisive = [s for s in statuses if s in (PASSED, FAILED)]
    if not decisive:
        return SKIPPED_ONLY
    if all(s == PASSED for s in decisive):
        return STABLE_PASS
    if all(s == FAILED for s in decisive):
        return STABLE_FAIL
    earlier = decisive[:-1]
    if decisive[-1] == FAILED and earlier and all(s == PASSED for s in earlier):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs and classify every test identifier.

    ``runs`` is oldest first.  Each run contributes one observation per
    ``<testcase>``; a test identifier appearing several times in one run
    contributes one observation per occurrence.  Tests are returned sorted
    by flakiness (descending), then failure count (descending), then
    identifier (ascending).

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if any run is invalid (see :func:`parse_run_outcomes`).
    """
    _validate_runs(runs)
    histories: dict[str, list[RunObservation]] = {}
    for xml_text in runs:
        identifiers, observations = parse_run_outcomes(xml_text)
        for identifier, observation in zip(identifiers, observations):
            histories.setdefault(identifier, []).append(observation)

    tests = []
    for identifier, observations in histories.items():
        passed = sum(1 for o in observations if o.status == PASSED)
        failed = sum(1 for o in observations if o.status == FAILED)
        skipped = sum(1 for o in observations if o.status == SKIPPED)
        decisive = passed + failed
        tests.append(
            TestHistory(
                identifier=identifier,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=passed / decisive if decisive else None,
                duration_p95=duration_p95(o.duration for o in observations),
                classification=_classify([o.status for o in observations]),
                observations=tuple(observations),
            )
        )
    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict; tests appear in the report's ranked order.

    Keys are sorted at serialisation time by :func:`report_to_json`.  Free text
    from the reports is never included, only identifiers and numbers.
    """
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "runs_observed": t.runs_observed,
                "pass_rate": _round(t.pass_rate),
                "duration_p95": _round(t.duration_p95),
                "flakiness": _round(t.flakiness),
            }
            for t in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialise the report as deterministic JSON (sorted keys, 2-space indent)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def report_to_markdown(report: FlakinessReport, limit: int | None = None) -> str:
    """Render a Markdown triage table ranked by flakiness then failure count.

    ``limit`` (if given) must be a non-negative int and caps the number of rows.
    Raises:
        TypeError: if ``limit`` is not an int or None (bools are rejected).
        ValueError: if ``limit`` is negative.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an int or None")
        if limit < 0:
            raise ValueError("limit must be non-negative")
    rows = report.tests if limit is None else report.tests[:limit]
    lines = [
        "| Rank | Test | Classification | Failed | Passed | Skipped | Pass rate "
        "| Duration p95 (s) | Flakiness |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.failed} | {t.passed} | {t.skipped} | {_fmt(t.pass_rate)} "
            f"| {_fmt(t.duration_p95)} | {_fmt(t.flakiness)} |"
        )
    return "\n".join(lines) + "\n"

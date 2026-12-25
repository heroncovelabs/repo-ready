"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``), parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so entities are never defined or expanded.

Runs are given oldest first.  For every test, only runs in which it executed
(passed or failed) count towards its classification; skipped and absent runs
are ignored.  With the executed outcomes in run order, a test is:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped in every run) are listed separately.
Reports are ranked by flakiness (outcome flips between consecutive executed
runs), then failure count, then test id, and rendered as sorted JSON or a
Markdown triage table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when a test id appears more than once in one run.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failures": self.failures,
            "flips": self.flips,
            "outcomes": list(self.outcomes),
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passes": self.passes,
            "skips": self.skips,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "summary": self.summary(),
            "tests": [test.to_dict() for test in self.tests],
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML run into results keyed by ``classname.name``.

    A case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  If a test id
    appears more than once, the worst status wins and durations are summed.

    Raises:
        TypeError: if ``xml_text`` is neither ``str`` nor ``bytes``.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is not well-formed, has a non-JUnit root element, or carries an
            invalid ``time`` attribute.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML must be UTF-8 encoded") from None
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be str or bytes")
    if not xml_text.strip():
        raise ValueError("JUnit XML document is empty")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.test_id)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(case.test_id, status, previous.duration + case.duration)
        results[case.test_id] = case
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[CaseResult | None]) -> TestFlakiness | None:
    outcomes = tuple(SKIPPED if result is None else result.status for result in results)
    executed = [result for result in results if result is not None and result.status != SKIPPED]
    if not executed:
        return None
    statuses = [result.status for result in executed]
    passes = statuses.count(PASSED)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(statuses),
        outcomes=outcomes,
        passes=passes,
        failures=statuses.count(FAILED),
        skips=sum(1 for result in results if result is not None and result.status == SKIPPED),
        flips=sum(1 for before, after in zip(statuses, statuses[1:]) if before != after),
        pass_rate=Fraction(passes, len(statuses)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML runs (oldest first) and classify every test.

    ``outcomes`` on each result lists the status per run, using ``skipped``
    for runs in which the test was skipped or absent.  Tests are ranked by
    flips (descending), failures (descending), then test id.
    """
    parsed = [parse_junit_run(run) for run in runs]
    test_ids = sorted({test_id for run in parsed for test_id in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        aggregated = _aggregate(test_id, [run.get(test_id) for run in parsed])
        if aggregated is None:
            skipped_only.append(test_id)
        else:
            tests.append(aggregated)
    tests.sort(key=lambda test: (-test.flips, -test.failures, test.test_id))
    return FlakinessReport(len(parsed), tuple(tests), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        executed = test.passes + test.failures
        lines.append(
            f"| {rank} | {_md_cell(test.test_id)} | {test.classification} "
            f"| {test.passes}/{executed} ({float(test.pass_rate):.1%}) "
            f"| {test.failures} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(_md_cell(t) for t in report.skipped_only)]
    return "\n".join(lines) + "\n"

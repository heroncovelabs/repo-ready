"""Parse JUnit XML from several CI runs and classify tests by stability.

:func:`parse_junit_xml` turns one JUnit XML document into a tuple of
:class:`TestCase` records.  :func:`classify_runs` takes the parsed runs in
chronological order (oldest first) and assigns every executed test one of
four classifications:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    every executed run before the latest one passed, and the latest failed.
``flaky``
    the executed outcomes mix passes and failures in any other pattern.

Skipped runs are ignored for classification, pass rates and durations.  A
test that was never executed in any run is not classified; its identifier is
listed in ``TriageReport.not_executed`` instead.

Rendering is deterministic: :func:`render_json` and :func:`render_markdown`
order tests by flakiness (highest first), then failure count (highest first),
then identifier.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``DOCTYPE`` or ``ENTITY`` declaration is rejected before parsing, so no entity
is defined or expanded (fail-closed, including inside comments).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TestCase:
    """One test case from one run.

    ``duration`` is in seconds, or ``None`` when the report did not give one.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one executed test across the analysed runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float | None

    @property
    def failure_count(self) -> int:
        """Number of executed runs in which the test failed."""
        return self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "flakiness": self.flakiness,
            "failure_count": self.failure_count,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class TriageReport:
    """Classifications for all executed tests, ranked for triage."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestClassification, ...]
    not_executed: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, in a fixed key order."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


# ---------------------------------------------------------------------------
# JUnit XML parsing


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _junit_case(element: ET.Element) -> TestCase:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(element.get("time"), identifier)
    return TestCase(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[TestCase, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Every ``<testcase>`` element is read regardless of nesting under
    ``<testsuites>`` or ``<testsuite>``, and namespaces are ignored.  A case
    with a ``<failure>`` or ``<error>`` child is failed, one with a
    ``<skipped>`` child is skipped, and any other case passed.  The identifier
    is ``classname.name``.  Failure messages and output are not kept.

    Empty, whitespace-only or ``<testsuites/>``-style documents yield an empty
    tuple.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        ValueError: if the document contains a ``DOCTYPE`` or ``ENTITY``
            declaration, is not well-formed, or has an invalid ``time``
            attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _junit_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


# ---------------------------------------------------------------------------
# Multi-run aggregation


def _merge_run(cases: Iterable[TestCase]) -> dict[str, TestCase]:
    """Collapse duplicate identifiers within one run.

    A test is failed if any of its entries failed, otherwise passed if any
    passed, otherwise skipped.  Durations of the entries are summed when all
    of them have one.
    """
    grouped: dict[str, list[TestCase]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    merged: dict[str, TestCase] = {}
    for identifier, entries in grouped.items():
        statuses = {entry.status for entry in entries}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        durations = [entry.duration for entry in entries]
        duration = (
            sum(d for d in durations if d is not None)
            if all(d is not None for d in durations)
            else None
        )
        merged[identifier] = TestCase(identifier, status, duration)
    return merged


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the smallest value covering 95% of samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) using integers
    return ordered[rank - 1]


def _classify_one(
    identifier: str,
    history: Sequence[tuple[str, float | None]],
) -> TestClassification | None:
    """Classify one test from its per-run ``(status, duration)`` history."""
    executed = [(status, duration) for status, duration in history if status != SKIPPED]
    if not executed:
        return None

    statuses = [status for status, _ in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    skipped = len(history) - len(executed)
    count = len(statuses)

    if failed == count:
        classification = STABLE_FAIL
    elif passed == count:
        classification = STABLE_PASS
    elif statuses[-1] == FAILED and all(s == PASSED for s in statuses[:-1]):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flips = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)
    flakiness = flips / (count - 1) if count > 1 else 0.0

    durations = [d for _, d in executed if d is not None]
    return TestClassification(
        identifier=identifier,
        classification=classification,
        runs=count,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=passed / count,
        flakiness=flakiness,
        duration_p95=_p95(durations),
    )


def classify_runs(runs: Sequence[Iterable[TestCase]]) -> TriageReport:
    """Classify every test across ``runs``, which must be ordered oldest first.

    A run that does not mention a test contributes nothing to that test's
    history.  The ``pass_rate`` is ``passed / (passed + failed)``, computed over
    executed runs only.  ``duration_p95`` is the nearest-rank 95th percentile
    of durations from executed runs that reported one.

    Tests are returned ranked by flakiness (descending), then failure count
    (descending), then identifier.
    """
    merged_runs = [_merge_run(run) for run in runs]

    histories: dict[str, list[tuple[str, float | None]]] = {}
    for merged in merged_runs:
        for identifier, case in merged.items():
            histories.setdefault(identifier, []).append((case.status, case.duration))

    classified: list[TestClassification] = []
    not_executed: list[str] = []
    for identifier in sorted(histories):
        result = _classify_one(identifier, histories[identifier])
        if result is None:
            not_executed.append(identifier)
        else:
            classified.append(result)

    classified.sort(key=lambda t: (-t.flakiness, -t.failure_count, t.identifier))
    return TriageReport(
        run_count=len(merged_runs),
        tests=tuple(classified),
        not_executed=tuple(not_executed),
    )


# ---------------------------------------------------------------------------
# Rendering


def render_json(report: TriageReport) -> str:
    """Render the report as JSON with sorted keys and a trailing newline."""
    payload = {
        "run_count": report.run_count,
        "summary": report.counts(),
        "tests": [test.to_dict() for test in report.tests],
        "not_executed": list(report.not_executed),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_markdown(report: TriageReport) -> str:
    """Render the report as a Markdown triage table with a trailing newline."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("_No executed tests._")
    else:
        lines += [
            "| Rank | Test | Classification | Passed/Executed | Failed | Skipped "
            "| Pass rate | Flakiness | Duration p95 (s) |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                "| {rank} | {name} | {cls} | {passed}/{runs} | {failed} | {skipped} "
                "| {rate:.6f} | {flaky:.6f} | {p95} |".format(
                    rank=rank,
                    name=_md_cell(test.identifier),
                    cls=test.classification,
                    passed=test.passed,
                    runs=test.runs,
                    failed=test.failed,
                    skipped=test.skipped,
                    rate=test.pass_rate,
                    flaky=test.flakiness,
                    p95=_fmt_seconds(test.duration_p95),
                )
            )
    if report.not_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_md_cell(name)}" for name in report.not_executed]
    return "\n".join(lines) + "\n"

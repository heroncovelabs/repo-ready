"""Aggregate ordered JUnit XML runs and classify tests as stable or flaky.

Each CI run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents carrying a ``<!DOCTYPE>`` declaration are rejected before parsing so
no entities are defined or expanded.  Free text (failure messages, captured
output) is dropped, so nothing a test printed reaches the report.

Per test, only runs where the test actually executed (not skipped) count.
Within one run, duplicate identifiers are merged: failed if any executed copy
failed, passed if any executed copy passed, skipped if every copy was skipped.
Tests that never executed in any run are left out of the report.

Classification over the ordered executed statuses:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: a run of passes followed by a run of failures that
  reaches the latest executed run (passed earlier, failing ever since).
* ``flaky``: any other mix of passes and failures.

Pass rate and flakiness are exact :class:`fractions.Fraction` values.
Flakiness is ``min(passed, failed) / executed``, so stable tests score 0.
Duration p95 uses the nearest-rank method over the executed-run durations.

Histories are ranked by flakiness, then failure count (both descending), then
identifier (ascending), and rendered as sorted JSON or a Markdown table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class CaseRun:
    """One test's normalized outcome within a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Cross-run statistics and classification for one test."""

    identifier: str
    classification: str
    runs_executed: int
    passed: int
    failed: int
    skipped_runs: int
    pass_rate: Fraction
    duration_p95: float
    flakiness: Fraction


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test histories for an ordered list of runs."""

    run_count: int
    histories: tuple[TestHistory, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, every category present."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for history in self.histories:
            result[history.classification] += 1
        return result


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; missing or blank means 0.0 seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"time attribute must be a finite non-negative number for {identifier!r}"
        )
    return value


def _case_from_element(testcase: ET.Element) -> CaseRun:
    """Classify one ``<testcase>`` element, keeping its duration."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseRun(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseRun, ...]:
    """Parse one JUnit XML report into per-``<testcase>`` outcomes.

    Namespaces are ignored and nesting under ``<testsuites>``/``<testsuite>``
    does not matter.  A ``<failure>`` or ``<error>`` child means failed, a
    ``<skipped>`` child means skipped, anything else passed.  Empty or
    whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.  Messages never include document text.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _collapse_run(cases: Sequence[CaseRun]) -> dict[str, CaseRun]:
    """Merge duplicate identifiers within one run.

    The merged status is failed if any executed copy failed, passed if any
    executed copy passed, and skipped if every copy was skipped.  Duration is
    the sum over executed copies.
    """
    grouped: dict[str, list[CaseRun]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    merged: dict[str, CaseRun] = {}
    for identifier, items in grouped.items():
        executed = [item for item in items if item.status != SKIPPED]
        if not executed:
            status = SKIPPED
        elif any(item.status == FAILED for item in executed):
            status = FAILED
        else:
            status = PASSED
        duration = sum(item.duration for item in executed)
        merged[identifier] = CaseRun(identifier, status, duration)
    return merged


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered, non-empty list of executed PASSED/FAILED statuses."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED) if FAILED in statuses else len(statuses)
    if first_fail > 0 and all(status == FAILED for status in statuses[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _history(identifier: str, runs: Sequence[CaseRun | None]) -> TestHistory | None:
    """Build the history of one test from its per-run outcomes.

    ``runs`` holds one entry per run in order; ``None`` means the test was
    absent from that run.  Returns ``None`` if it never executed.
    """
    executed = [run for run in runs if run is not None and run.status != SKIPPED]
    if not executed:
        return None
    statuses = [run.status for run in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    total = len(executed)
    skipped_runs = sum(1 for run in runs if run is not None and run.status == SKIPPED)
    flakiness = Fraction(min(passed, failed), total)
    return TestHistory(
        identifier=identifier,
        classification=_classify(statuses),
        runs_executed=total,
        passed=passed,
        failed=failed,
        skipped_runs=skipped_runs,
        pass_rate=Fraction(passed, total),
        duration_p95=_nearest_rank_p95([run.duration for run in executed]),
        flakiness=flakiness,
    )


def analyze_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Classify every test across ordered JUnit XML runs.

    ``xml_reports`` is a sequence of JUnit XML documents, oldest run first.
    Tests that never executed in any run are omitted.  An empty sequence
    yields an empty report with ``run_count`` 0.

    Raises:
        TypeError: if ``xml_reports`` is a string or bytes, or any element is
            not a string.
        ValueError: propagated from :func:`parse_junit_run`.
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of JUnit XML strings")
    per_run: list[dict[str, CaseRun]] = []
    for report in xml_reports:
        if not isinstance(report, str):
            raise TypeError("each JUnit XML report must be a str")
        per_run.append(_collapse_run(parse_junit_run(report)))

    identifiers = sorted({ident for run in per_run for ident in run})
    histories = []
    for identifier in identifiers:
        history = _history(identifier, [run.get(identifier) for run in per_run])
        if history is not None:
            histories.append(history)
    histories.sort(key=lambda h: (-h.flakiness, -h.failed, h.identifier))
    return FlakinessReport(run_count=len(per_run), histories=tuple(histories))


def _fraction_text(value: Fraction) -> str:
    """Render an exact fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report as deterministic, key-sorted JSON.

    Fractions are written as exact ``"numerator/denominator"`` strings.
    """
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [
            {
                "identifier": history.identifier,
                "classification": history.classification,
                "runs_executed": history.runs_executed,
                "passed": history.passed,
                "failed": history.failed,
                "skipped_runs": history.skipped_runs,
                "pass_rate": _fraction_text(history.pass_rate),
                "flakiness": _fraction_text(history.flakiness),
                "duration_p95": history.duration_p95,
            }
            for history in report.histories
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, ranked as in the report."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, history in enumerate(report.histories, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    _markdown_cell(history.identifier),
                    history.classification,
                    str(history.runs_executed),
                    str(history.passed),
                    str(history.failed),
                    str(history.skipped_runs),
                    _fraction_text(history.pass_rate),
                    _fraction_text(history.flakiness),
                    f"{history.duration_p95:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"

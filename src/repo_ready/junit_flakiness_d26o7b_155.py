"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Runs are supplied in CI order (oldest first) and every test is
classified from its outcome sequence across those runs:

* ``stable_pass``      - every executed run passed.
* ``stable_fail``      - every executed run failed.
* ``newly_regressed``  - passed in earlier runs, then failed in every run
  since (exactly one pass-to-fail transition, ending in a failure).
* ``flaky``            - any other mix of passes and failures.

Skipped outcomes are not executed: they do not count towards pass rates,
durations or classification.  A test skipped in every run is listed under
``skipped_only`` instead.  Within a single run, a repeated identifier is
failed if any occurrence failed, otherwise passed if any occurrence passed.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseRecord:
    """One ``<testcase>`` outcome from a single run."""

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestAssessment:
    """Cross-run assessment of one executed test."""

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    flakiness: float

    def as_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "duration_p95": self.duration_p95,
            "flakiness": self.flakiness,
        }


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("malformed testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite, non-negative number")
    return value


def _case_from_element(element: ET.Element) -> CaseRecord:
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
    return CaseRecord(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML run into its ``<testcase>`` records, in report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has a root other than ``testsuites``/``testsuite``, or
            has a malformed ``time`` attribute.  Messages never include
            document content.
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
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _SUITE_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(records: Iterable[CaseRecord]) -> dict[str, CaseRecord]:
    """Collapse one run to a single record per identifier (see module doc)."""
    merged: dict[str, CaseRecord] = {}
    for record in records:
        previous = merged.get(record.identifier)
        if previous is None:
            merged[record.identifier] = record
            continue
        if record.status == FAILED or previous.status == FAILED:
            status = FAILED
        elif record.status == PASSED or previous.status == PASSED:
            status = PASSED
        else:
            status = SKIPPED
        merged[record.identifier] = CaseRecord(
            identifier=record.identifier,
            status=status,
            duration=max(previous.duration, record.duration),
        )
    return merged


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: an observed value, no interpolation."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[bool]) -> str:
    """Classify an executed outcome sequence (``True`` = passed, in CI order)."""
    if all(statuses):
        return STABLE_PASS
    if not any(statuses):
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 1 and statuses[0] and not statuses[-1]:
        return NEWLY_REGRESSED
    return FLAKY


@dataclass(frozen=True)
class AggregateReport:
    """Result of aggregating ordered runs."""

    run_count: int
    tests: tuple[TestAssessment, ...]
    skipped_only: tuple[str, ...]


def classify_runs(runs: Sequence[Iterable[CaseRecord]]) -> AggregateReport:
    """Aggregate ordered CI runs (oldest first) into ranked assessments.

    Tests are ranked by flakiness (descending), then failed count (descending),
    then identifier, so the output is deterministic for a given input.
    """
    per_run = [_run_outcomes(run) for run in runs]
    histories: dict[str, list[CaseRecord]] = {}
    for outcomes in per_run:
        for identifier, record in outcomes.items():
            histories.setdefault(identifier, []).append(record)

    assessments: list[TestAssessment] = []
    skipped_only: list[str] = []
    for identifier in sorted(histories):
        executed = [r for r in histories[identifier] if r.status != SKIPPED]
        skipped = len(histories[identifier]) - len(executed)
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [r.status == PASSED for r in executed]
        passed = sum(statuses)
        failed = len(statuses) - passed
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0
        assessments.append(
            TestAssessment(
                identifier=identifier,
                classification=_classify(statuses),
                executed=len(statuses),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=passed / len(statuses),
                duration_p95=_p95([r.duration for r in executed]),
                flakiness=flakiness,
            )
        )
    assessments.sort(key=lambda a: (-a.flakiness, -a.failed, a.identifier))
    return AggregateReport(
        run_count=len(per_run),
        tests=tuple(assessments),
        skipped_only=tuple(skipped_only),
    )


def build_report(runs: Sequence[Iterable[CaseRecord]]) -> dict[str, object]:
    """Return a JSON-ready mapping summarising the aggregated runs."""
    report = classify_runs(runs)
    counts = {
        name: sum(1 for t in report.tests if t.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    return {
        "run_count": report.run_count,
        "counts": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [t.as_dict() for t in report.tests],
    }


def render_json(report: Mapping[str, object]) -> str:
    """Serialize a report from :func:`build_report` as deterministic JSON."""
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _md_cell(value: object) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def render_markdown(report: Mapping[str, object]) -> str:
    """Render a report from :func:`build_report` as a ranked Markdown triage table."""
    tests = report["tests"]
    assert isinstance(tests, list)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report['run_count']}",
        "",
        "| Rank | Test | Classification | Pass rate | Passed/Executed | Failed | Skipped | Flakiness | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(tests, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    _md_cell(test["identifier"]),
                    _md_cell(test["classification"]),
                    f"{test['pass_rate']:.4f}",
                    f"{test['passed']}/{test['executed']}",
                    str(test["failed"]),
                    str(test["skipped"]),
                    f"{test['flakiness']:.4f}",
                    f"{test['duration_p95']:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"

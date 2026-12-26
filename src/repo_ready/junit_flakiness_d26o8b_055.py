"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

``parse_junit_run`` reads one JUnit XML report with :mod:`xml.etree.ElementTree`
and returns one :class:`CaseResult` per ``<testcase>``.  Any document that
declares a ``DOCTYPE`` or ``ENTITY`` is rejected before parsing (fail-closed),
so no entity is ever defined or expanded.

``analyze_runs`` takes the reports of several CI runs, in chronological order,
and classifies every test as:

- ``stable_pass``: never failed in an executed run;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed in a leading block of runs, then failed in every
  later executed run (exactly one pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Skipped runs are ignored for classification and pass rates.  A test that was
only ever skipped has no failures, so it is reported as ``stable_pass`` with
no pass rate.  Durations feed a nearest-rank p95 over the executed runs.

``build_report`` returns a plain dict whose ``tests`` list is ranked by
flakiness (flip rate), then failure count, then identifier.  ``to_json`` and
``to_markdown`` render that dict deterministically.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a single report.

    ``identifier`` is ``classname.name`` (or ``name`` without a class), and
    ``duration`` is the ``time`` attribute in seconds, or ``None`` when it is
    missing, unparsable, negative or not finite.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated history of one test across the ordered runs."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flip_rate: float
    duration_p95: float | None


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute, returning ``None`` if it is unusable."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _case_result(testcase: ET.Element) -> CaseResult:
    """Build a :class:`CaseResult` from one ``<testcase>`` element."""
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_duration(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Empty or whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, or is not
            well-formed XML.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_DECLARATION_RE.search(text):
        raise ValueError(
            "JUnit XML with a DOCTYPE or ENTITY declaration is not supported"
        )
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_statuses(results: Sequence[CaseResult]) -> dict[str, tuple[str, float | None]]:
    """Collapse one run to a status and duration per identifier.

    A test that appears several times in one run fails if any copy failed,
    passes if any copy passed, and is skipped otherwise.  Durations of the
    executed copies are summed.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in results:
        grouped.setdefault(case.identifier, []).append(case)

    collapsed: dict[str, tuple[str, float | None]] = {}
    for identifier, cases in grouped.items():
        statuses = {case.status for case in cases}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        durations = [
            case.duration
            for case in cases
            if case.status != SKIPPED and case.duration is not None
        ]
        collapsed[identifier] = (status, sum(durations) if durations else None)
    return collapsed


def _classify(outcomes: list[bool]) -> str:
    """Classify ordered executed outcomes (``True`` means passed)."""
    if all(outcomes):
        return STABLE_PASS
    if not any(outcomes):
        return STABLE_FAIL
    changes = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    if changes == 1 and outcomes[0]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integers
    return ordered[rank - 1]


def analyze_runs(xml_documents: Sequence[str]) -> list[FlakinessRecord]:
    """Classify every test seen in the ordered JUnit XML reports.

    ``xml_documents`` lists one report per CI run, oldest first.  Records are
    returned in triage order: highest flip rate first, then most failures,
    then identifier.

    Raises:
        TypeError: if ``xml_documents`` is a string or contains a non-string.
        ValueError: as for :func:`parse_junit_run`.
    """
    if isinstance(xml_documents, str):
        raise TypeError("xml_documents must be a sequence of str, not str")
    per_run = [_run_statuses(parse_junit_run(doc)) for doc in xml_documents]

    identifiers = sorted({name for run in per_run for name in run})
    records: list[FlakinessRecord] = []
    for identifier in identifiers:
        history = [run[identifier] for run in per_run if identifier in run]
        executed = [status for status, _ in history if status != SKIPPED]
        outcomes = [status == PASSED for status in executed]
        passed = outcomes.count(True)
        failed = outcomes.count(False)
        changes = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
        flip_rate = changes / (len(outcomes) - 1) if len(outcomes) > 1 else 0.0
        durations = [
            duration
            for status, duration in history
            if status != SKIPPED and duration is not None
        ]
        records.append(
            FlakinessRecord(
                identifier=identifier,
                classification=_classify(outcomes) if outcomes else STABLE_PASS,
                runs=len(history),
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=len(history) - len(executed),
                pass_rate=passed / len(executed) if executed else None,
                flip_rate=flip_rate,
                duration_p95=_p95(durations),
            )
        )
    records.sort(key=lambda r: (-r.flip_rate, -r.failed, r.identifier))
    return records


def build_report(xml_documents: Sequence[str]) -> dict:
    """Return the JSON-ready report for the ordered CI runs.

    The ``tests`` list is already in triage order; ``summary`` counts tests per
    classification.
    """
    records = analyze_runs(xml_documents)
    summary = {name: 0 for name in CLASSIFICATIONS}
    for record in records:
        summary[record.classification] += 1
    return {
        "runs": len(xml_documents),
        "summary": summary,
        "tests": [dataclasses.asdict(record) for record in records],
    }


def to_json(report: dict) -> str:
    """Render a report as JSON with sorted keys and a trailing newline."""
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: dict) -> str:
    """Render a report as a Markdown triage table in ranked order."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report['runs']}",
        "",
        "| Rank | Test | Class | Runs | Executed | Pass rate | Failures "
        "| Flip rate | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report["tests"], start=1):
        lines.append(
            f"| {rank} | {_cell(test['identifier'])} | {test['classification']} "
            f"| {test['runs']} | {test['executed']} | {_fmt(test['pass_rate'])} "
            f"| {test['failed']} | {_fmt(test['flip_rate'])} "
            f"| {_fmt(test['duration_p95'])} |"
        )
    return "\n".join(lines) + "\n"

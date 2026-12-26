"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one JUnit XML report with
:mod:`xml.etree.ElementTree` and returns its test cases with their status and
``time`` attribute.  Documents containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration anywhere are rejected before parsing (fail-closed), so no entity
is defined or expanded.

:func:`analyze_runs` takes outcomes from an ordered sequence of CI runs and
classifies every executed test as one of:

* ``stable_pass``      - every executed outcome passed;
* ``stable_fail``      - every executed outcome failed;
* ``newly_regressed``  - passed in one or more earlier runs, then failed in a
  single unbroken streak up to the latest executed run (``P+F+``);
* ``flaky``            - any other mix of passes and failures.

Skipped outcomes are excluded from pass rates and transitions.  A test that was
only ever skipped has no executed outcome and is listed under ``unclassified``.

:func:`to_json` and :func:`to_markdown` render a report deterministically;
verdicts are ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_HISTORY_CHARS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_FORBIDDEN_DECLARATIONS = ("<!doctype", "<!entity")


@dataclass(frozen=True)
class CaseResult:
    """One test case from one report: identifier, status and duration (s)."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestVerdict:
    """Aggregated history and classification of one executed test."""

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
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Ordered verdicts for every executed test across the analysed runs."""

    run_count: int
    verdicts: tuple[TestVerdict, ...]
    unclassified: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of verdicts per classification, in a fixed key order."""
        return {
            name: sum(1 for v in self.verdicts if v.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Return every ``<testcase>`` in document order as :class:`CaseResult`.

    Works for ``<testsuites>`` or a bare ``<testsuite>`` root; namespaces are
    ignored.  An empty or whitespace-only document, or a suite with no cases,
    yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  Messages
            never echo document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return ()
    lowered = text.lower()
    if any(marker in lowered for marker in _FORBIDDEN_DECLARATIONS):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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


def _run_status(outcomes: Sequence[CaseResult]) -> str:
    """Collapse duplicate identifiers within one run: any failure wins."""
    statuses = {case.status for case in outcomes}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(history: str) -> str:
    """Classify an executed history made only of ``P`` and ``F`` characters."""
    if "F" not in history:
        return STABLE_PASS
    if "P" not in history:
        return STABLE_FAIL
    stripped = history.lstrip("P").rstrip("F")
    if not stripped and history.startswith("P") and history.endswith("F"):
        # P+F+ : passed before, then a single unbroken failure streak.
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify tests across ``runs``, given oldest first.

    Each element of ``runs`` is the list of :class:`CaseResult` from one CI run
    (an empty list is a run with no tests).  A test absent from a run is not
    counted for that run.
    """
    per_test: dict[str, list[tuple[str, float | None]]] = {}
    for run in runs:
        grouped: dict[str, list[CaseResult]] = {}
        for case in run:
            grouped.setdefault(case.identifier, []).append(case)
        for identifier, outcomes in grouped.items():
            status = _run_status(outcomes)
            durations = [c.duration for c in outcomes if c.duration is not None]
            # Keep one history entry per run; durations are gathered separately.
            per_test.setdefault(identifier, []).append((status, durations))

    verdicts: list[TestVerdict] = []
    unclassified: list[str] = []
    for identifier in sorted(per_test):
        entries = per_test[identifier]
        history = "".join(_HISTORY_CHARS[status] for status, _ in entries)
        passed = history.count("P")
        failed = history.count("F")
        skipped = history.count("S")
        executed = passed + failed
        if executed == 0:
            unclassified.append(identifier)
            continue

        executed_history = history.replace("S", "")
        transitions = sum(
            1 for a, b in zip(executed_history, executed_history[1:]) if a != b
        )
        flakiness = transitions / (executed - 1) if executed > 1 else 0.0
        durations = [d for status, ds in entries if status != SKIPPED for d in ds]
        verdicts.append(
            TestVerdict(
                identifier=identifier,
                classification=_classify(executed_history),
                runs=executed,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=passed / executed,
                flakiness=flakiness,
                duration_p95=_p95(durations),
                history=history,
            )
        )

    verdicts.sort(key=lambda v: (-v.flakiness, -v.failed, v.identifier))
    return FlakinessReport(
        run_count=len(runs),
        verdicts=tuple(verdicts),
        unclassified=tuple(unclassified),
    )


def analyze_junit_documents(documents: Sequence[str]) -> FlakinessReport:
    """Parse each JUnit XML document (oldest first) and analyse the runs."""
    return analyze_runs([parse_junit_xml(text) for text in documents])


def _report_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "run_count": report.run_count,
        "classification_counts": report.counts(),
        "unclassified": list(report.unclassified),
        "verdicts": [
            {
                "identifier": v.identifier,
                "classification": v.classification,
                "runs": v.runs,
                "passed": v.passed,
                "failed": v.failed,
                "skipped": v.skipped,
                "pass_rate": v.pass_rate,
                "flakiness": v.flakiness,
                "duration_p95": v.duration_p95,
                "history": v.history,
            }
            for v in report.verdicts
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and a trailing newline."""
    return json.dumps(_report_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
    ]
    counts = report.counts()
    lines.append(
        "Classifications: "
        + ", ".join(f"{name}={counts[name]}" for name in CLASSIFICATIONS)
    )
    lines.append("")
    if not report.verdicts:
        lines.append("No executed tests.")
    else:
        lines.append(
            "| Rank | Test | Class | Runs | Passed | Failed | Pass rate "
            "| Flakiness | p95 (s) | History |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for rank, v in enumerate(report.verdicts, start=1):
            p95 = "" if v.duration_p95 is None else repr(v.duration_p95)
            lines.append(
                f"| {rank} | {_md_cell(v.identifier)} | {v.classification} "
                f"| {v.runs} | {v.passed} | {v.failed} | {v.pass_rate!r} "
                f"| {v.flakiness!r} | {p95} | {_md_cell(v.history)} |"
            )
    if report.unclassified:
        lines.append("")
        lines.append("Not classified (skipped in every run): " + ", ".join(
            _md_cell(name) for name in report.unclassified
        ))
    return "\n".join(lines) + "\n"

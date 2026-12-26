"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run's JUnit XML report is parsed with :mod:`xml.etree.ElementTree`.
Documents that contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere
are rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Free text in the reports (failure messages, captured output) is
dropped, so only identifiers, statuses and durations leave the parser.

Outcomes are aggregated across ordered CI runs.  Skipped cases are not
executions: they do not count towards pass rates, durations or transitions.
A test with no executed outcome at all is listed as ``skipped_only`` rather
than classified.  For the executed outcomes of one test, in run order:

* ``stable_pass``: every execution passed;
* ``stable_fail``: every execution failed;
* ``newly_regressed``: passed in every execution up to some point, then failed
  in every execution after it (``P+ F+``);
* ``flaky``: any other mix of passes and failures.

The triage report ranks tests by flakiness score, then failure count, then
identifier, so the output is byte-for-byte reproducible for the same inputs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
# Any DTD markup that could define or reference entities.  Matched anywhere in
# the document (not only the prolog) so that nothing slips past the check.
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` outcome from a JUnit XML report.

    ``identifier`` is ``classname.name`` (or ``name`` when no class is given),
    ``status`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`, and
    ``duration`` is the ``time`` attribute in seconds (``0.0`` when absent).
    """

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across ordered CI runs."""

    identifier: str
    classification: str
    executions: int
    passes: int
    failures: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None

    @property
    def failure_count(self) -> int:
        return self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the analysed runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero counts."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def parse_junit_xml(xml_text: str) -> tuple[JUnitCase, ...]:
    """Return every ``<testcase>`` in document order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  Messages
            never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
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


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_from_element(element: ET.Element) -> JUnitCase:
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

    raw_time = element.get("time")
    duration = 0.0
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError(f"invalid time attribute on {identifier!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid time attribute on {identifier!r}")
    return JUnitCase(identifier=identifier, status=status, duration=duration)


def _classify(passed: Sequence[bool]) -> str:
    """Classify an ordered, non-empty sequence of execution outcomes."""
    if all(passed):
        return STABLE_PASS
    if not any(passed):
        return STABLE_FAIL
    first_failure = passed.index(False)
    if first_failure >= 1 and not any(passed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def analyze_runs(runs: Iterable[Iterable[JUnitCase]]) -> FlakinessReport:
    """Classify tests from ordered CI runs (earliest run first).

    Each element of ``runs`` is the list of :class:`JUnitCase` outcomes for
    one CI run, e.g. the output of :func:`parse_junit_xml`.
    """
    history: dict[str, list[tuple[bool, float]]] = {}
    seen: set[str] = set()
    run_count = 0
    for run in runs:
        run_count += 1
        for case in run:
            seen.add(case.identifier)
            if case.status == SKIPPED:
                continue
            history.setdefault(case.identifier, []).append(
                (case.status == PASSED, case.duration)
            )

    tests: list[TestFlakiness] = []
    for identifier in sorted(history):
        outcomes = history[identifier]
        passed = [ok for ok, _ in outcomes]
        executions = len(passed)
        passes = sum(passed)
        transitions = sum(
            1 for before, after in zip(passed, passed[1:]) if before != after
        )
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(passed),
                executions=executions,
                passes=passes,
                failures=executions - passes,
                transitions=transitions,
                pass_rate=Fraction(passes, executions),
                flakiness=(
                    Fraction(transitions, executions - 1) if executions > 1
                    else Fraction(0)
                ),
                duration_p95=_p95([duration for _, duration in outcomes]),
            )
        )

    ranked = tuple(sorted(tests, key=_rank_key))
    skipped_only = tuple(sorted(name for name in seen if name not in history))
    return FlakinessReport(
        run_count=run_count, tests=ranked, skipped_only=skipped_only
    )


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness, -test.failures, test.identifier)


def _fraction_to_json(value: Fraction) -> float:
    return float(value)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable mapping of the report."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executions": test.executions,
                "passes": test.passes,
                "failures": test.failures,
                "transitions": test.transitions,
                "pass_rate": _fraction_to_json(test.pass_rate),
                "pass_rate_exact": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
                "flakiness": _fraction_to_json(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Serialise the report as deterministic JSON (sorted keys, LF newline)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    counts = report.counts()
    lines.append(
        "Classifications: "
        + ", ".join(f"{name}={counts[name]}" for name in CLASSIFICATIONS)
    )
    lines.append("")
    if not report.tests:
        lines.append("No executed tests to classify.")
    else:
        lines += [
            "| Rank | Test | Classification | Runs | Passes | Failures | "
            "Pass rate | Flakiness | Duration p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
            lines.append(
                f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
                f"{test.executions} | {test.passes} | {test.failures} | "
                f"{test.pass_rate.numerator}/{test.pass_rate.denominator} | "
                f"{test.flakiness.numerator}/{test.flakiness.denominator} | {p95} |"
            )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"

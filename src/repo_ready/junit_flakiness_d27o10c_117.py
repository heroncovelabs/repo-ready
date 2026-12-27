"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one JUnit XML report with the standard library
:mod:`xml.etree.ElementTree`.  The parser itself refuses any ``<!DOCTYPE>``
declaration, because entities can only be declared there.  The check happens
inside the parser (a ``TreeBuilder`` whose ``doctype()`` raises), not in a
search of the bytes or the text, so UTF-16 documents without a byte order mark
and text decoded from them are refused too.  Every parse failure is reported
as :class:`ValueError` without document content.

:func:`aggregate_runs` takes the parsed reports of an ordered list of CI runs
and classifies each test identifier:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    passed in some earlier runs, then failed in every later run (one
    pass-to-fail transition that is never recovered).
``flaky``
    any other mix of passes and failures, including recoveries.

Skipped runs are not executed and are left out of pass rates and transitions.
A test that was skipped in every run it appears in is listed under
``not_executed`` instead of being classified.

Rates are exact :class:`fractions.Fraction` values, serialised as ``"p/q"``
strings.  Duration p95 uses the nearest-rank method.  Output is sorted, so the
same input always produces byte-identical JSON and Markdown.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNNAMED = "<unnamed>"


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element from a single JUnit report.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    Free text such as failure messages and captured output is not kept.
    """

    identifier: str
    classname: str
    name: str
    status: str
    duration: float | None


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # type: ignore[override]
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or _UNNAMED

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(element.get("time"), identifier)
    return CaseResult(identifier, classname, name, status, duration)


def parse_junit_xml(data: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    ``data`` may be ``str`` or ``bytes``; bytes are handed to the parser
    unchanged so its own encoding detection applies (including UTF-16 without
    a byte order mark).  Every ``<testcase>`` at any depth is counted, and XML
    namespaces are ignored.  Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE (and so any entity
            declaration), is malformed, or has an invalid ``time`` attribute.
            The message never includes document content.
    """
    if isinstance(data, str):
        text = data.lstrip(_BOM)
        if not text.strip():
            return ()
        payload: str | bytes = text
    elif isinstance(data, (bytes, bytearray)):
        payload = bytes(data)
        if not payload.strip():
            return ()
    else:
        raise TypeError("data must be str or bytes")

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except ValueError:  # raised by _RejectDoctypeBuilder.doctype()
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except Exception:  # fail closed on anything else the parser raises
        raise ValueError("JUnit XML could not be parsed") from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


@dataclass(frozen=True)
class _RunEntry:
    """One test identifier as seen in one run, after collapsing duplicates."""

    status: str
    duration: float | None
    classname: str
    name: str


def _run_outcomes(cases: Iterable[CaseResult]) -> dict[str, _RunEntry]:
    """Collapse one run's cases per identifier.

    A test fails if any of its entries failed, passes if any passed, and is
    skipped otherwise.  Durations of duplicate entries are summed.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    outcomes: dict[str, _RunEntry] = {}
    for identifier, entries in grouped.items():
        statuses = {entry.status for entry in entries}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        durations = [e.duration for e in entries if e.duration is not None]
        duration = sum(durations) if durations else None
        first = entries[0]
        outcomes[identifier] = _RunEntry(
            status, duration, first.classname, first.name
        )
    return outcomes


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return round(ordered[rank - 1], 6)


def _classify(passes: Sequence[bool]) -> str:
    """Classify a non-empty, ordered sequence of executed outcomes."""
    if all(passes):
        return STABLE_PASS
    if not any(passes):
        return STABLE_FAIL
    # P+ F+ : passes, then failures that never recover.
    first_fail = passes.index(False)
    if all(not p for p in passes[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


@dataclass(frozen=True)
class TestTrend:
    """Aggregated history of one test identifier across ordered runs."""

    identifier: str
    classname: str
    name: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float | None
    pass_rate: Fraction
    flakiness: Fraction

    @property
    def failure_count(self) -> int:
        return self.failed

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classname": self.classname,
            "name": self.name,
            "classification": self.classification,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": _fraction_str(self.pass_rate),
            "flakiness": _fraction_str(self.flakiness),
            "failure_count": self.failure_count,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across the runs."""

    run_count: int
    tests: tuple[TestTrend, ...]
    not_executed: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, object]:
        counts: dict[str, int] = {
            STABLE_PASS: 0,
            STABLE_FAIL: 0,
            FLAKY: 0,
            NEWLY_REGRESSED: 0,
        }
        for trend in self.tests:
            counts[trend.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": dict(sorted(counts.items())),
            "tests": [trend.to_dict() for trend in self.tests],
            "not_executed": list(self.not_executed),
        }

    def to_json(self) -> str:
        """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table, ranked by flakiness then failure count."""
        lines = [
            f"# Flaky test triage ({self.run_count} runs)",
            "",
            "| Rank | Test | Class | Executed | Passed | Failed | Skipped "
            "| Pass rate | Flakiness | Transitions | p95 (s) | Status |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for rank, trend in enumerate(self.tests, start=1):
            p95 = "-" if trend.duration_p95 is None else f"{trend.duration_p95:.3f}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        _md_cell(trend.name or trend.identifier),
                        _md_cell(trend.classname or "-"),
                        str(trend.executed),
                        str(trend.passed),
                        str(trend.failed),
                        str(trend.skipped),
                        _fraction_str(trend.pass_rate),
                        _fraction_str(trend.flakiness),
                        str(trend.transitions),
                        p95,
                        trend.classification,
                    ]
                )
                + " |"
            )
        if self.not_executed:
            lines.extend(
                [
                    "",
                    "Not executed (skipped in every run): "
                    + ", ".join(_md_cell(i) for i in self.not_executed),
                ]
            )
        return "\n".join(lines) + "\n"


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Classify tests across ordered CI runs.

    ``runs`` is ordered oldest first; each element is the output of
    :func:`parse_junit_xml` for that run.  A run that does not mention a test
    does not count for or against it; only the runs where the test appears are
    considered, in their given order.  An empty list of runs, or runs with no
    test cases, produce an empty report.
    """
    per_run = [_run_outcomes(run) for run in runs]

    identifiers = sorted({ident for outcomes in per_run for ident in outcomes})

    trends: list[TestTrend] = []
    not_executed: list[str] = []
    for identifier in identifiers:
        entries = [outcomes[identifier] for outcomes in per_run if identifier in outcomes]
        statuses = [entry.status for entry in entries]
        durations = [entry.duration for entry in entries if entry.duration is not None]

        executed = [s for s in statuses if s != SKIPPED]
        if not executed:
            not_executed.append(identifier)
            continue

        passes = [s == PASSED for s in executed]
        passed = sum(passes)
        n = len(passes)
        transitions = sum(1 for a, b in zip(passes, passes[1:]) if a != b)
        trends.append(
            TestTrend(
                identifier=identifier,
                classname=entries[0].classname,
                name=entries[0].name,
                classification=_classify(passes),
                executed=n,
                passed=passed,
                failed=n - passed,
                skipped=len(statuses) - n,
                transitions=transitions,
                duration_p95=_nearest_rank_p95(durations),
                pass_rate=Fraction(passed, n),
                flakiness=Fraction(transitions, n - 1) if n > 1 else Fraction(0),
            )
        )

    trends.sort(key=lambda t: (-t.flakiness, -t.failure_count, t.identifier))
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(trends),
        not_executed=tuple(not_executed),
    )

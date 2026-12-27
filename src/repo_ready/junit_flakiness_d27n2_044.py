"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``parse_junit_xml`` turns one JUnit XML report (``str`` or ``bytes``) into a
:class:`JunitRun`.  ``analyze_runs`` takes the reports of several CI runs in
chronological order and classifies every test as:

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - passed in one or more leading runs, then failed in
  every later executed run (a single pass-to-fail transition that persists);
* ``flaky``            - any other mixture of passing and failing runs.

Skipped outcomes are not executed: they are excluded from pass rates and
classification.  A test observed only as skipped is listed as unclassified.

Pass rates and flakiness are exact :class:`fractions.Fraction` values.  The
p95 duration uses the nearest-rank method on the observed durations, so it is
always one of the observed values.

The XML parser is :mod:`xml.etree.ElementTree` with a target whose
``doctype()`` hook raises.  The parser itself therefore refuses any DOCTYPE
(the only place entities can be declared), whatever the encoding; detection
does not rely on inspecting the bytes or text, so UTF-16 documents with or
without a byte order mark are covered too.  Malformed or rejected documents
raise ``ValueError`` without echoing document content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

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


class _DoctypeRejected(ValueError):
    """Raised from the parser target when a DOCTYPE declaration is seen."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder whose ``doctype()`` hook refuses every declaration.

    Expat reports DOCTYPE declarations (and therefore internal ENTITY
    declarations) to the target; raising here aborts the parse before any
    entity can be defined.
    """

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise _DoctypeRejected()


@dataclass(frozen=True)
class CaseResult:
    """One test case from one run: identifier, status and duration in seconds."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class JunitRun:
    """The test cases of one JUnit XML report, in report order."""

    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes and classification of one test across runs."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    flakiness: Fraction
    p95_duration_s: float

    @property
    def failure_count(self) -> int:
        return self.failed_runs


@dataclass(frozen=True)
class UnclassifiedTest:
    """A test that was only ever skipped, so it could not be classified."""

    identifier: str
    skipped_runs: int


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across the analysed runs.

    ``tests`` is ranked by flakiness (highest first), then failure count, then
    identifier.  ``unclassified`` is sorted by identifier.
    """

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unclassified: tuple[UnclassifiedTest, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping with exact fractions as strings."""
        return {
            "run_count": self.run_count,
            "tests": [
                {
                    "rank": rank,
                    "identifier": test.identifier,
                    "classification": test.classification,
                    "executed_runs": test.executed_runs,
                    "passed_runs": test.passed_runs,
                    "failed_runs": test.failed_runs,
                    "skipped_runs": test.skipped_runs,
                    "failure_count": test.failure_count,
                    "pass_rate": str(test.pass_rate),
                    "flakiness": str(test.flakiness),
                    "p95_duration_s": test.p95_duration_s,
                }
                for rank, test in enumerate(self.tests, start=1)
            ],
            "unclassified": [
                {"identifier": item.identifier, "skipped_runs": item.skipped_runs}
                for item in self.unclassified
            ],
        }

    def to_json(self) -> str:
        """Return deterministic JSON (sorted keys, two-space indent)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Return a Markdown triage report ranked like :attr:`tests`."""
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
            "| Rank | Test | Classification | Executed | Passed | Failed | "
            "Skipped | Pass rate | Flakiness | Failures | p95 (s) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rank, test in enumerate(self.tests, start=1):
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        _md_cell(test.identifier),
                        test.classification,
                        str(test.executed_runs),
                        str(test.passed_runs),
                        str(test.failed_runs),
                        str(test.skipped_runs),
                        _format_fraction(test.pass_rate),
                        _format_fraction(test.flakiness),
                        str(test.failure_count),
                        f"{test.p95_duration_s:.3f}",
                    ]
                )
                + " |"
            )
        if not self.tests:
            lines.append("| - | _no classified tests_ |  |  |  |  |  |  |  |  |  |")
        if self.unclassified:
            lines.extend(
                [
                    "",
                    "## Unclassified (skipped only)",
                    "",
                    "| Test | Skipped |",
                    "|---|---:|",
                ]
            )
            lines.extend(
                f"| {_md_cell(item.identifier)} | {item.skipped_runs} |"
                for item in self.unclassified
            )
        return "\n".join(lines) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator} ({float(value) * 100:.2f}%)"


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; absent means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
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
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_xml(document: str | bytes) -> JunitRun:
    """Parse one JUnit XML report into a :class:`JunitRun`.

    Every ``<testcase>`` element is read, whatever its nesting and namespace.
    A case with a ``<failure>`` or ``<error>`` child is failed, one with a
    ``<skipped>`` child is skipped, and any other case passed.  Missing
    ``time`` attributes count as zero seconds.

    Empty or whitespace-only documents yield a run with no cases.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (including any ENTITY
            declaration), is not well-formed, or has an invalid ``time``
            attribute.  The message never includes document content.
    """
    if isinstance(document, str):
        text = document.lstrip(_BOM)
        if not text.strip():
            return JunitRun(cases=())
        payload: str | bytes = text
    elif isinstance(document, bytes):
        if not document.strip():
            return JunitRun(cases=())
        payload = document
    else:
        raise TypeError("document must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except _DoctypeRejected:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration is not supported"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )
    return JunitRun(cases=cases)


def _run_outcomes(run: JunitRun) -> dict[str, tuple[str, float]]:
    """Collapse a run to one (status, duration) per identifier.

    Duplicate identifiers within one run are merged: failed if any copy
    failed, otherwise passed if any copy passed, otherwise skipped; durations
    are summed.
    """
    merged: dict[str, tuple[str, float]] = {}
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    for case in run.cases:
        if case.identifier in merged:
            status, duration = merged[case.identifier]
            if rank[case.status] > rank[status]:
                status = case.status
            merged[case.identifier] = (status, duration + case.duration_s)
        else:
            merged[case.identifier] = (case.status, case.duration_s)
    return merged


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def classify_outcomes(statuses: Sequence[str]) -> str | None:
    """Classify a test from its ordered statuses, or ``None`` if never executed.

    Skipped statuses are ignored.  See the module docstring for the rules.
    """
    executed = [status for status in statuses if status != SKIPPED]
    if not executed:
        return None
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_fail = executed.index(FAILED)
    if first_fail >= 1 and all(
        status == PASSED for status in executed[:first_fail]
    ) and all(status == FAILED for status in executed[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[str | bytes | JunitRun]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test seen in them.

    Each element is a JUnit XML document or an already-parsed
    :class:`JunitRun`; order is chronological and matters for transitions.
    Tests absent from a run contribute nothing to that run.

    Raises:
        TypeError: if an element is not a document, a string/bytes or a run.
        ValueError: if any document is rejected by :func:`parse_junit_xml`.
    """
    per_run: list[dict[str, tuple[str, float]]] = []
    for run in runs:
        parsed = run if isinstance(run, JunitRun) else parse_junit_xml(run)
        per_run.append(_run_outcomes(parsed))

    history: dict[str, list[tuple[str, float]]] = {}
    for outcomes in per_run:
        for identifier, outcome in outcomes.items():
            history.setdefault(identifier, []).append(outcome)

    classified: list[TestFlakiness] = []
    unclassified: list[UnclassifiedTest] = []
    for identifier in sorted(history):
        observations = history[identifier]
        statuses = [status for status, _ in observations]
        durations = [duration for _, duration in observations]
        category = classify_outcomes(statuses)
        skipped = statuses.count(SKIPPED)
        if category is None:
            unclassified.append(UnclassifiedTest(identifier, skipped))
            continue
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        executed = passed + failed
        classified.append(
            TestFlakiness(
                identifier=identifier,
                classification=category,
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped,
                pass_rate=Fraction(passed, executed),
                flakiness=Fraction(min(passed, failed), executed),
                p95_duration_s=_p95(durations),
            )
        )

    ranked = sorted(
        classified,
        key=lambda test: (-test.flakiness, -test.failed_runs, test.identifier),
    )
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(ranked),
        unclassified=tuple(unclassified),
    )

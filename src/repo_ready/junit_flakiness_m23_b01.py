"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``str``) with a ``<testsuites>`` or
``<testsuite>`` root; runs are given oldest first.  XML namespaces are ignored
and suites may be nested.  Any DOCTYPE declaration, and therefore any entity
declaration, is rejected.

Outcomes: ``<failure>``/``<error>`` means failed; otherwise ``<skipped>`` or a
``status`` of ``notrun``, ``disabled`` or ``skipped`` means skipped; otherwise
passed.  A passed case with Surefire ``<flakyFailure>``/``<flakyError>``
children was retried within the run.

A test is identified by ``(classname, name)``.  Repeated entries in one run
are merged: failed beats passed, which beats skipped, and durations are summed.

Classification uses executed (passed or failed) runs only:

- ``flaky``: any run was retried, or outcomes are mixed in any way other than
  the one below (including a failing test that has since been fixed);
- ``stable_pass`` / ``stable_fail``: every execution passed / failed;
- ``newly_regressed``: one or more passes followed only by failures.

Tests never executed get no class and are listed as ``skipped_only``.

Flakiness is the share of adjacent attempts whose outcome changes (a retried
run counts as a failed then a passed attempt).  The pass rate is passed runs
over executed runs.  The duration p95 is the nearest-rank percentile of the
timed, executed runs.  Ratios and durations are exact.

Deliberate limits: one document per run; suite names and timestamps are not
part of a test's identity; ``time`` is a non-negative ASCII number (optional
exponent or ``,`` thousands separators) of at most :data:`MAX_TIME_CHARS`
characters and :data:`MAX_DECIMAL_PLACES` decimal places, and a test's total
per run is at most :data:`MAX_DURATION_SECONDS`.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = 1_000_000_000
MAX_DECIMAL_PLACES = 30
MAX_TIME_CHARS = 64

_OUTCOMES = (SKIPPED, PASSED, FAILED)  # ascending merge precedence
_CLASSES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_PRECISION = 100
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(
    r"\+?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
    re.ASCII,
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~#])")


class JUnitFlakinessError(ValueError):
    """Raised for malformed, empty or out-of-range input."""


class UnsafeXMLError(JUnitFlakinessError):
    """Raised when a document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The merged result of one test in one run.

    ``classname`` may be empty.  ``duration`` is ``None`` when not reported.

    Raises:
        TypeError: if a field has the wrong type.
        JUnitFlakinessError: if ``name`` is blank, ``outcome`` is unknown,
            ``duration`` is out of range, or a non-passed case is ``retried``.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None = None
    retried: bool = False

    def __post_init__(self) -> None:
        for field in ("classname", "name", "outcome"):
            if not isinstance(getattr(self, field), str):
                raise TypeError(f"{field} must be a str")
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")
        if not self.name.strip():
            raise JUnitFlakinessError("test name must not be blank")
        if self.outcome not in _OUTCOMES:
            raise JUnitFlakinessError("unknown outcome")
        if self.retried and self.outcome != PASSED:
            raise JUnitFlakinessError("only a passed case can be retried")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestHistory:
    """One test across the ordered runs; ``None`` marks a run without it.

    Raises:
        TypeError: if a field or entry has the wrong type.
        JUnitFlakinessError: if ``name`` is blank, every entry is ``None``
            (including an empty tuple), or an entry belongs to another test.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    runs: tuple[CaseResult | None, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.classname, str) or not isinstance(self.name, str):
            raise TypeError("classname and name must be str")
        if not isinstance(self.runs, tuple) or not all(
            run is None or isinstance(run, CaseResult) for run in self.runs
        ):
            raise TypeError("runs must be a tuple of CaseResult or None")
        if not self.name.strip():
            raise JUnitFlakinessError("test name must not be blank")
        present = [run for run in self.runs if run is not None]
        if not present:
            raise JUnitFlakinessError("history needs at least one result")
        key = (self.classname, self.name)
        if any((run.classname, run.name) != key for run in present):
            raise JUnitFlakinessError("history mixes different tests")

    def _count(self, outcome: str) -> int:
        return sum(run is not None and run.outcome == outcome for run in self.runs)

    @property
    def passes(self) -> int:
        """Number of runs in which the test passed."""
        return self._count(PASSED)

    @property
    def failures(self) -> int:
        """Number of runs in which the test failed."""
        return self._count(FAILED)

    @property
    def skips(self) -> int:
        """Number of runs in which the test was skipped."""
        return self._count(SKIPPED)

    def _attempts(self) -> list[str]:
        attempts: list[str] = []
        for run in self.runs:
            if run is None or run.outcome == SKIPPED:
                continue
            if run.retried:
                attempts.append(FAILED)
            attempts.append(run.outcome)
        return attempts

    @property
    def classification(self) -> str | None:
        """One of the four classes, or ``None`` if never executed."""
        attempts = self._attempts()
        if not attempts:
            return None
        if any(run is not None and run.retried for run in self.runs):
            return FLAKY
        if FAILED not in attempts:
            return STABLE_PASS
        if PASSED not in attempts:
            return STABLE_FAIL
        if PASSED not in attempts[attempts.index(FAILED) :]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> Fraction:
        """Share of adjacent attempts whose outcome differs."""
        attempts = self._attempts()
        if len(attempts) < 2:
            return Fraction(0)
        changes = sum(a != b for a, b in zip(attempts, attempts[1:]))
        return Fraction(changes, len(attempts) - 1)

    @property
    def pass_rate(self) -> Fraction | None:
        """Passed runs over executed runs, or ``None`` if never executed."""
        executed = self.passes + self.failures
        return Fraction(self.passes, executed) if executed else None

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration, or ``None`` if untimed."""
        durations = sorted(
            run.duration
            for run in self.runs
            if run is not None
            and run.outcome != SKIPPED
            and run.duration is not None
        )
        if not durations:
            return None
        return durations[(95 * len(durations) + 99) // 100 - 1]


@dataclass(frozen=True)
class TriageReport:
    """Histories for every test seen over ``run_count`` runs.

    ``tests`` is empty when every run had only empty suites.

    Raises:
        TypeError: if a field or entry has the wrong type.
        JUnitFlakinessError: if ``run_count`` is below 1, a history's length
            differs from it, or a test appears twice.
    """

    run_count: int
    tests: tuple[TestHistory, ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestHistory) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestHistory")
        if self.run_count < 1:
            raise JUnitFlakinessError("run_count must be at least 1")
        if any(len(test.runs) != self.run_count for test in self.tests):
            raise JUnitFlakinessError("history length differs from run_count")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise JUnitFlakinessError("duplicate test in report")

    @property
    def ranked(self) -> tuple[TestHistory, ...]:
        """Executed tests by flakiness, then failures (both descending), name."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is not None),
                key=lambda t: (-t.flakiness, -t.failures, t.classname, t.name),
            )
        )

    @property
    def skipped_only(self) -> tuple[TestHistory, ...]:
        """Tests never executed, sorted by class name and name."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is None),
                key=lambda t: (t.classname, t.name),
            )
        )


def _check_duration(duration: Decimal) -> None:
    """Validate the type and range of a duration."""
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION_SECONDS:
        raise JUnitFlakinessError("duration out of range")
    if duration.as_tuple().exponent < -MAX_DECIMAL_PLACES:
        raise JUnitFlakinessError("duration has too many decimal places")


def _parse_time(value: str | None) -> Decimal | None:
    """Parse a ``time`` attribute."""
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise JUnitFlakinessError("invalid time attribute")
    try:
        duration = Decimal(text.replace(",", ""))
    except ArithmeticError:  # exponent beyond what Decimal can hold
        raise JUnitFlakinessError("invalid time attribute") from None
    _check_duration(duration)
    return duration


def _reject_doctype(*_args: object) -> None:
    raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")


def _parse_tree(text: str) -> ET.Element:
    """Parse XML, refusing any document type declaration."""
    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = _reject_doctype
    guard.EntityDeclHandler = _reject_doctype
    try:
        guard.Parse(text, True)
        return ET.fromstring(text)
    except (expat.ExpatError, ET.ParseError, UnicodeError):
        raise JUnitFlakinessError("malformed JUnit XML") from None


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name")
    if name is None:
        raise JUnitFlakinessError("testcase without a name")
    children = {_local_name(child.tag) for child in element}
    status = element.get("status", "").lower()
    if children & {"failure", "error"}:
        outcome = FAILED
    elif "skipped" in children or status in ("notrun", "disabled", "skipped"):
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        outcome=outcome,
        duration=_parse_time(element.get("time")),
        retried=outcome == PASSED and bool(children & {"flakyFailure", "flakyError"}),
    )


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Merge two entries of the same test from one run."""
    outcome = max(first.outcome, second.outcome, key=_OUTCOMES.index)
    times = [d for d in (first.duration, second.duration) if d is not None]
    with localcontext() as context:
        context.prec = _PRECISION
        duration = sum(times[1:], times[0]) if times else None
    return CaseResult(
        first.classname,
        first.name,
        outcome,
        duration,
        outcome == PASSED and (first.retried or second.retried),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run into merged results sorted by ``(classname, name)``.

    Empty suites yield an empty tuple; an empty or blank document is an error.

    Raises:
        TypeError: if ``xml_text`` is not a str.
        UnsafeXMLError: if the document has a DOCTYPE or ENTITY declaration.
        JUnitFlakinessError: if the document is blank or malformed, is not a
            JUnit report, has a misplaced or unnamed ``<testcase>``, or has an
            invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitFlakinessError("JUnit XML document is empty")
    root = _parse_tree(text)
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError("root must be <testsuites> or <testsuite>")

    results: dict[tuple[str, str], CaseResult] = {}
    visited = 0
    suites = [root]
    while suites:
        suite = suites.pop()
        in_suite = _local_name(suite.tag) == "testsuite"
        for child in suite:
            tag = _local_name(child.tag)
            if tag == "testsuite":
                suites.append(child)
            elif tag == "testcase" and in_suite:
                visited += 1
                case = _case_result(child)
                key = (case.classname, case.name)
                results[key] = _merge(results[key], case) if key in results else case
    # Fail closed rather than silently drop a case found anywhere else.
    if visited != sum(_local_name(e.tag) == "testcase" for e in root.iter()):
        raise JUnitFlakinessError("<testcase> outside a <testsuite>")
    return tuple(results[key] for key in sorted(results))


def classify_runs(run_documents: Sequence[str]) -> TriageReport:
    """Aggregate JUnit XML documents, ordered oldest run first.

    Raises:
        TypeError: if ``run_documents`` is not a non-string sequence of str.
        UnsafeXMLError: if a document has a DOCTYPE or ENTITY declaration.
        JUnitFlakinessError: if there are no runs or a document is invalid.
            Messages name the zero-based run index.
    """
    if isinstance(run_documents, (str, bytes, bytearray)) or not isinstance(
        run_documents, Sequence
    ):
        raise TypeError("run_documents must be a sequence of str")
    if not all(isinstance(document, str) for document in run_documents):
        raise TypeError("every run document must be a str")
    if not run_documents:
        raise JUnitFlakinessError("at least one run is required")

    histories: dict[tuple[str, str], list[CaseResult | None]] = {}
    for index, document in enumerate(run_documents):
        try:
            cases = parse_junit_xml(document)
        except JUnitFlakinessError as exc:
            raise type(exc)(f"run {index}: {exc}") from None
        for case in cases:
            runs = histories.setdefault(
                (case.classname, case.name), [None] * len(run_documents)
            )
            runs[index] = case
    return TriageReport(
        len(run_documents),
        tuple(TestHistory(*key, tuple(histories[key])) for key in sorted(histories)),
    )


def _ratio(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    if value is None:
        return None
    with localcontext() as context:
        context.prec = _PRECISION
        return format(abs(value).normalize(), "f")


def _row(rank: int, test: TestHistory) -> dict[str, object]:
    return {
        "rank": rank,
        "classname": test.classname,
        "name": test.name,
        "classification": test.classification,
        "flakiness": _ratio(test.flakiness),
        "pass_rate": _ratio(test.pass_rate),
        "passes": test.passes,
        "failures": test.failures,
        "skips": test.skips,
        "duration_p95_seconds": _seconds(test.duration_p95),
        "history": [ABSENT if run is None else run.outcome for run in test.runs],
    }


def render_json(report: TriageReport) -> str:
    """Render a report as sorted-key JSON ending in a newline.

    Ratios are ``"n/d"`` strings and durations are decimal strings.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    rows = [_row(rank, test) for rank, test in enumerate(report.ranked, 1)]
    payload = {
        "run_count": report.run_count,
        "summary": {
            name: sum(row["classification"] == name for row in rows)
            for name in _CLASSES
        },
        "tests": rows,
        "skipped_only": [
            {"classname": t.classname, "name": t.name, "skips": t.skips}
            for t in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe for one Markdown table cell."""
    text = "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
        for c in text
    )
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(report: TriageReport) -> str:
    """Render a report as a Markdown triage table ending in a newline.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.ranked, 1):
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.classification} | {_ratio(test.flakiness)} "
            f"| {test.failures} | {_ratio(test.pass_rate)} "
            f"| {_seconds(test.duration_p95) or '-'} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test | Skips |"]
        lines.append("| --- | --- | ---: |")
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} | {t.skips} |"
            for t in report.skipped_only
        ]
    return "\n".join(lines) + "\n"

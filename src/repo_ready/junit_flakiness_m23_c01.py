"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is one JUnit XML document; runs are given oldest first.  The root
must be ``<testsuites>`` or ``<testsuite>``, suites may nest, and XML
namespaces are ignored.  A test is identified by ``(classname, name)``; a case
without a ``classname`` uses the name of its enclosing suite.

Each ``<testcase>`` is one or more attempts: ``<failure>``, ``<error>``,
``<rerunFailure>`` or ``<rerunError>`` mean failed; ``<skipped>`` or
``status="notrun"`` mean skipped; Surefire's ``<flakyFailure>`` and
``<flakyError>`` mean a failed attempt followed by a passing one.  The outcome
of a test in a run combines all its attempts: ``flaky`` (both passed and
failed), ``failed``, ``passed``, ``skipped``, or ``absent``.

Classification considers only executed runs (not skipped or absent):

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: anything else, including a failure that was later fixed.

Tests never executed are listed separately and are not classified.  The pass
rate is the exact fraction of executed runs that passed.  The duration p95 is
the nearest-rank 95th percentile of the ``time`` of every non-skipped case.

Deliberate limits: documents are ``str`` only (the caller decodes files);
DOCTYPE and ENTITY declarations are rejected; ``time`` is an unsigned decimal
number (optional exponent of up to two digits, or comma thousands separators)
of at most :data:`MAX_TIME_CHARS` characters and at most
:data:`MAX_DURATION_SECONDS`.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
FLAKY_RUN = "flaky"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_TIME_CHARS = 32
MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_OUTCOMES = frozenset({PASSED, FAILED, FLAKY_RUN, SKIPPED, ABSENT})
_EXECUTED = frozenset({PASSED, FAILED, FLAKY_RUN})
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(
    r"(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?"
    r"|[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?)"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


class JUnitError(ValueError):
    """Base error for rejected JUnit input."""


class JUnitFormatError(JUnitError):
    """The document is empty, malformed or not a JUnit report."""


class JUnitSecurityError(JUnitError):
    """The document declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``outcome`` is ``passed``, ``failed``, ``flaky`` or ``skipped`` and
    ``duration`` is in seconds, or ``None`` when no ``time`` was recorded.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, ``outcome`` is unknown or
            ``duration`` is out of range.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _OUTCOMES - {ABSENT}:
            raise ValueError("unknown case outcome")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestReport:
    """The history of one executed test, one outcome per run, oldest first.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, an outcome is unknown, no run
            executed the test or ``duration_p95`` is out of range.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str, ...]
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcomes, tuple) or not all(
            isinstance(item, str) for item in self.outcomes
        ):
            raise TypeError("outcomes must be a tuple of str")
        if not set(self.outcomes) <= _OUTCOMES:
            raise ValueError("unknown run outcome")
        if not set(self.outcomes) & _EXECUTED:
            raise ValueError("outcomes must include an executed run")
        _check_duration(self.duration_p95)

    @property
    def executed(self) -> tuple[str, ...]:
        """Outcomes of the runs that executed the test, in run order."""
        return tuple(item for item in self.outcomes if item in _EXECUTED)

    @property
    def classification(self) -> str:
        """One of the four classification constants."""
        executed = self.executed
        seen = set(executed)
        if seen == {PASSED}:
            return STABLE_PASS
        if seen == {FAILED}:
            return STABLE_FAIL
        if seen == {PASSED, FAILED}:
            first_failure = executed.index(FAILED)
            if PASSED not in executed[first_failure:]:
                return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed cleanly."""
        executed = self.executed
        return Fraction(executed.count(PASSED), len(executed))

    @property
    def failure_count(self) -> int:
        """Number of runs with at least one failed attempt."""
        return sum(item in (FAILED, FLAKY_RUN) for item in self.outcomes)

    @property
    def flakiness(self) -> Fraction:
        """Score from 0 to 1; zero unless the test is classified ``flaky``.

        Outcome changes between consecutive executed runs plus runs that were
        flaky internally, divided by the number of chances for either.
        """
        if self.classification != FLAKY:
            return Fraction(0)
        executed = self.executed
        mixed = executed.count(FLAKY_RUN)
        changes = sum(a != b for a, b in zip(executed, executed[1:]))
        return Fraction(changes + mixed, len(executed) - 1 + mixed)


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated result of several runs.

    ``tests`` holds executed tests in triage order (flakiness, then failure
    count, both descending, then class and name).  ``skipped_only`` holds the
    sorted ``(classname, name)`` pairs of tests that never executed.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is below 1, a history does not match it,
            entries are out of order or a test is listed twice.
    """

    run_count: int
    tests: tuple[TestReport, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestReport) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestReport")
        if not isinstance(self.skipped_only, tuple) or not all(
            isinstance(key, tuple) and len(key) == 2 for key in self.skipped_only
        ):
            raise TypeError("skipped_only must be a tuple of pairs")
        for classname, name in self.skipped_only:
            _check_identity(classname, name)
        if any(len(test.outcomes) != self.run_count for test in self.tests):
            raise ValueError("every history must have run_count outcomes")
        if list(self.tests) != sorted(self.tests, key=_rank):
            raise ValueError("tests must be in triage order")
        if list(self.skipped_only) != sorted(self.skipped_only):
            raise ValueError("skipped_only must be sorted")
        keys = [(test.classname, test.name) for test in self.tests]
        keys.extend(self.skipped_only)
        if len(set(keys)) != len(keys):
            raise ValueError("a test is listed more than once")


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identifier."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


def _check_duration(duration: object) -> None:
    """Validate an optional duration in seconds."""
    if duration is None:
        return
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


def _rank(test: TestReport) -> tuple[Fraction, int, str, str]:
    """Sort key for the triage order."""
    return (-test.flakiness, -test.failure_count, test.classname, test.name)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_declarations(text: str) -> None:
    """Reject a DOCTYPE or ENTITY declaration in the XML prolog.

    Declarations are only well-formed there, so CDATA or comments that merely
    mention them elsewhere are accepted.  The scan is linear in the input.
    """
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if text.startswith(("<!DOCTYPE", "<!ENTITY"), position):
            raise JUnitSecurityError("DOCTYPE and ENTITY declarations are rejected")
        if text.startswith("<?", position):
            opening, closing = "<?", "?>"
        elif text.startswith("<!--", position):
            opening, closing = "<!--", "-->"
        else:
            return
        end = text.find(closing, position + len(opening))
        if end < 0:
            return  # unterminated: the XML parser reports it
        position = end + len(closing)


def _duration(value: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to seconds."""
    if value is None:
        return None
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(value.strip()):
        raise JUnitFormatError("testcase has a malformed time attribute")
    duration = Decimal(value.strip().replace(",", ""))
    if duration > MAX_DURATION_SECONDS:
        raise JUnitFormatError("testcase time is out of range")
    return duration


def _case(element: ET.Element, suite_name: str) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name") or ""
    if not name.strip():
        raise JUnitFormatError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILURE_TAGS:
        outcome = FAILED
    elif tags & _FLAKY_TAGS:
        outcome = FLAKY_RUN
    elif "skipped" in tags or element.get("status") == "notrun":
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        classname=element.get("classname") or suite_name,
        name=name,
        outcome=outcome,
        duration=_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    A document with empty suites yields an empty tuple.  Empty or blank text
    is rejected, since it usually means a report was not written.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitSecurityError: if the document declares a DOCTYPE or ENTITY.
        JUnitFormatError: if the text is blank or not well-formed, the root is
            not a suite, a ``<testcase>`` is outside a suite or has no name, or
            a ``time`` is malformed or out of range.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise JUnitFormatError("JUnit XML is empty")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitFormatError("malformed JUnit XML") from None

    root_tag = _local_name(root.tag)
    if root_tag not in ("testsuites", "testsuite"):
        raise JUnitFormatError("root element must be testsuites or testsuite")
    cases: list[CaseResult] = []
    # An explicit stack keeps document order without recursion limits.
    stack: list[tuple[ET.Element, str]] = [(root, "")]
    while stack:
        element, parent_name = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_case(element, parent_name))
            continue
        suite_name = element.get("name") or parent_name if tag == "testsuite" else ""
        children = []
        for child in element:
            child_tag = _local_name(child.tag)
            if child_tag == "testcase" and tag != "testsuite":
                raise JUnitFormatError("testcase outside a testsuite")
            if child_tag in ("testsuite", "testcase"):
                children.append((child, suite_name))
        stack.extend(reversed(children))
    return tuple(cases)


def _run_outcome(outcomes: set[str]) -> str:
    """Combine the outcomes of one test's cases within a run."""
    if FLAKY_RUN in outcomes or {PASSED, FAILED} <= outcomes:
        return FLAKY_RUN
    for outcome in (FAILED, PASSED, SKIPPED):
        if outcome in outcomes:
            return outcome
    return ABSENT


def _p95(durations: list[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    return sorted(durations)[math.ceil(Fraction(95 * len(durations), 100)) - 1]


def aggregate_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents, ordered oldest first.

    At least one run is required; a run may contain only empty suites.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty.
        JUnitError: if any document is rejected by :func:`parse_junit_run`.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of str")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a str")
    if not runs:
        raise ValueError("at least one run is required")

    histories: dict[tuple[str, str], list[set[str]]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, run in enumerate(runs):
        for case in parse_junit_run(run):
            key = (case.classname, case.name)
            if key not in histories:
                histories[key] = [set() for _ in runs]
                durations[key] = []
            histories[key][index].add(case.outcome)
            if case.outcome != SKIPPED and case.duration is not None:
                durations[key].append(case.duration)

    tests: list[TestReport] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in histories.items():
        outcomes = tuple(_run_outcome(item) for item in history)
        if set(outcomes) & _EXECUTED:
            tests.append(TestReport(*key, outcomes, _p95(durations[key])))
        else:
            skipped_only.append(key)
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _fraction_text(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _duration_text(value: Decimal | None) -> str | None:
    """Format seconds exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: FlakinessReport) -> str:
    """Render a report as deterministic JSON ending in a newline.

    Pass rate and flakiness are exact ``"n/d"`` strings and ``duration_p95``
    is an exact decimal string in seconds, or ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in report.skipped_only
        ],
        "tests": [
            {
                "classification": test.classification,
                "classname": test.classname,
                "duration_p95": _duration_text(test.duration_p95),
                "failure_count": test.failure_count,
                "flakiness": _fraction_text(test.flakiness),
                "name": test.name,
                "outcomes": list(test.outcomes),
                "pass_rate": _fraction_text(test.pass_rate),
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(value: str) -> str:
    """Escape text for a Markdown table cell."""
    value = " ".join(value.splitlines()).replace("\t", " ")
    value = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", value)


def render_markdown(report: FlakinessReport) -> str:
    """Render the triage table as Markdown ending in a newline.

    Rows follow the report's triage order.  Never-executed tests are not rows;
    their number is stated below the table.  A report without executed tests
    yields a header-only table.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        duration = _duration_text(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.classification} | {_fraction_text(test.flakiness)} "
            f"| {test.failure_count} | {_fraction_text(test.pass_rate)} "
            f"| {'-' if duration is None else duration} |"
        )
    lines.extend(
        ["", f"Runs: {report.run_count}. Never executed: {len(report.skipped_only)}."]
    )
    return "\n".join(lines) + "\n"

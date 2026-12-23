"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one report, :func:`analyze_runs` aggregates an
ordered (oldest first) list of CI runs, and :func:`render_json` /
:func:`render_markdown` emit the triage tables.

A test is identified by its ``(classname, name)`` pair, taken verbatim.  Only
runs in which it passed or failed are *executed* runs; skipped and absent runs
are ignored by every metric:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, including a test that failed and then recovered.

Tests that were never executed have no classification and are listed in
``skipped_only``.  The pass rate is the exact fraction passes / executed.  The
p95 duration is the nearest-rank percentile of the executed runs that report a
``time``.  Flakiness is the share of adjacent executed runs whose outcome
changed for ``flaky`` tests, and zero for all other classes.  Rows are ranked
by flakiness, then failure count (both descending), then class and name.

Documents with a DOCTYPE (and therefore any ENTITY declaration) are rejected.
Failure messages and captured output are never retained.

Deliberate limits:

- one run is one XML document with a ``testsuites`` or ``testsuite`` root;
  sharded reports must be merged by the caller;
- if a test occurs several times in one run, the run counts once: failed if
  any occurrence failed, else passed if any passed, else skipped, with the
  longest reported duration of the executed occurrences;
- Surefire ``flakyFailure``/``flakyError``/``rerunFailure``/``rerunError``
  elements are ignored; only the final outcome of a test case counts;
- suite-level count attributes are ignored, and ``failure``, ``error`` or
  ``skipped`` elements outside a ``testcase`` are rejected;
- ``time`` is a non-negative decimal number of seconds (exponent notation is
  allowed, thousands separators are not), at most :data:`MAX_DURATION`, with at
  most :data:`MAX_TIME_DECIMALS` decimal places and :data:`MAX_TIME_CHARS`
  characters.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION = Decimal(1_000_000_000)
MAX_TIME_DECIMALS = 100
MAX_TIME_CHARS = 128

_TIME_RE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_OUTCOME_TAGS = frozenset({"failure", "error", "skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_MARKDOWN_SPECIAL = frozenset("\\`*_[]<>|#&~")


class JUnitParseError(ValueError):
    """A document is empty, malformed or not a valid JUnit report."""


class UnsafeXMLError(JUnitParseError):
    """A document carries a DOCTYPE or ENTITY declaration."""


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


def _check_duration(duration: object) -> None:
    """Validate a duration in seconds."""
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal")
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION:
        raise ValueError("duration is out of range")
    if duration.as_tuple().exponent < -MAX_TIME_DECIMALS:
        raise ValueError("duration has too many decimal places")


@dataclass(frozen=True)
class TestResult:
    """One test case occurrence in one report.

    ``classname`` may be empty.  ``duration`` is ``None`` when the report has
    no ``time`` attribute.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, or the status or duration invalid.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    status: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.status, str):
            raise TypeError("status must be a str")
        if self.status not in (PASSED, FAILED, SKIPPED):
            raise ValueError("unknown status")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestTriage:
    """The history of one executed test across all runs.

    ``outcomes`` has one entry per run, ``None`` where the test was absent.
    ``durations`` holds the reported times of executed runs, in run order.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, an outcome or duration is invalid,
            no run was executed, or durations outnumber executed runs.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str | None, ...]
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcomes, tuple) or not isinstance(self.durations, tuple):
            raise TypeError("outcomes and durations must be tuples")
        for outcome in self.outcomes:
            if outcome is not None and not isinstance(outcome, str):
                raise TypeError("outcomes must be str or None")
            if outcome not in (PASSED, FAILED, SKIPPED, None):
                raise ValueError("unknown outcome")
        for duration in self.durations:
            _check_duration(duration)
        if not self._executed:
            raise ValueError("a triaged test needs at least one executed run")
        if len(self.durations) > len(self._executed):
            raise ValueError("more durations than executed runs")

    @property
    def _executed(self) -> tuple[str, ...]:
        return tuple(o for o in self.outcomes if o in (PASSED, FAILED))

    @property
    def pass_count(self) -> int:
        """Number of runs in which the test passed."""
        return self.outcomes.count(PASSED)

    @property
    def failure_count(self) -> int:
        """Number of runs in which the test failed."""
        return self.outcomes.count(FAILED)

    @property
    def skip_count(self) -> int:
        """Number of runs in which the test was skipped."""
        return self.outcomes.count(SKIPPED)

    @property
    def classification(self) -> str:
        """One of the four classification constants."""
        executed = self._executed
        if FAILED not in executed:
            return STABLE_PASS
        if PASSED not in executed:
            return STABLE_FAIL
        first_failure = executed.index(FAILED)
        if PASSED not in executed[first_failure:]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.pass_count, len(self._executed))

    @property
    def flakiness(self) -> Fraction:
        """Outcome transition rate of a flaky test, otherwise zero."""
        if self.classification != FLAKY:
            return Fraction(0)
        executed = self._executed
        changes = sum(a != b for a, b in zip(executed, executed[1:]))
        return Fraction(changes, len(executed) - 1)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration, or ``None`` if untimed."""
        if not self.durations:
            return None
        rank = (95 * len(self.durations) + 99) // 100
        return sorted(self.durations)[rank - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """The aggregate of ``run_count`` ordered runs.

    ``tests`` is in rank order when built by :func:`analyze_runs`.
    ``skipped_only`` lists ``(classname, name)`` pairs never executed.  Both
    may be empty, as runs may contain only empty suites.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is below 1, a test's history length
            differs from it, or a test identity is repeated.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(self.skipped_only, tuple):
            raise TypeError("tests and skipped_only must be tuples")
        keys: list[tuple[str, str]] = []
        for test in self.tests:
            if not isinstance(test, TestTriage):
                raise TypeError("tests must contain TestTriage values")
            if len(test.outcomes) != self.run_count:
                raise ValueError("test history length differs from run_count")
            keys.append((test.classname, test.name))
        for key in self.skipped_only:
            if not isinstance(key, tuple):
                raise TypeError("skipped_only must contain tuples")
            if len(key) != 2:
                raise ValueError("skipped_only entries must be (classname, name)")
            _check_identity(*key)
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate test identity")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_declaration(*_args: object) -> None:
    raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")


def _load_xml(document: str | bytes) -> ET.Element:
    """Parse XML after a pass that refuses DTD declarations."""
    if isinstance(document, str):
        document = document.removeprefix("\ufeff")
    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _reject_declaration
    scanner.EntityDeclHandler = _reject_declaration
    try:
        scanner.Parse(document, True)
        return ET.fromstring(document)
    except JUnitParseError:
        raise
    except (expat.ExpatError, ET.ParseError, LookupError, ValueError):
        # The underlying message may quote document content, so drop it.
        raise JUnitParseError("malformed or unsupported XML") from None


def _parse_time(text: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to seconds."""
    if text is None:
        return None
    value = text.strip()
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(value):
        raise JUnitParseError("invalid testcase time")
    try:
        duration = Decimal(value)
        _check_duration(duration)
    except (ArithmeticError, ValueError):
        raise JUnitParseError("testcase time is out of range") from None
    return duration if duration else Decimal(0)


def _parse_case(element: ET.Element) -> TestResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & {"failure", "error"}:
        status = FAILED
    elif "skipped" in tags or element.get("status") == "notrun":
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(
        element.get("classname", ""), name, status, _parse_time(element.get("time"))
    )


def parse_junit_xml(document: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into results in document order.

    Suites may nest and namespaces are ignored.  A case with ``failure`` or
    ``error`` is failed; otherwise one with ``skipped`` or ``status="notrun"``
    is skipped.  An empty suite yields ``()``, but an empty document is an
    error.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        UnsafeXMLError: if it declares a DOCTYPE or ENTITY.
        JUnitParseError: if it is empty, malformed, not JUnit-shaped, or has a
            nameless test case or an invalid ``time``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    root = _load_xml(document)
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JUnitParseError("root element must be testsuites or testsuite")

    results: list[TestResult] = []
    stack = [root]
    while stack:
        element = stack.pop()
        parent = _local_name(element.tag)
        for child in element:
            tag = _local_name(child.tag)
            if (
                (tag == "testcase" and parent != "testsuite")
                or (tag == "testsuite" and parent not in _ROOT_TAGS)
                or tag == "testsuites"
                or (tag in _OUTCOME_TAGS and parent != "testcase")
            ):
                raise JUnitParseError("misplaced JUnit element")
        if parent == "testcase":
            results.append(_parse_case(element))
        stack.extend(reversed(element))
    return tuple(results)


def _collapse(results: tuple[TestResult, ...]) -> dict[tuple[str, str], tuple]:
    """Reduce one run to ``{identity: (status, duration)}``."""
    grouped: dict[tuple[str, str], list[TestResult]] = {}
    for result in results:
        grouped.setdefault((result.classname, result.name), []).append(result)
    collapsed = {}
    for key, group in grouped.items():
        statuses = {result.status for result in group}
        status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
        times = [
            r.duration
            for r in group
            if r.status != SKIPPED and r.duration is not None
        ]
        collapsed[key] = (status, max(times, default=None))
    return collapsed


def _rank_key(test: TestTriage) -> tuple[Fraction, int, str, str]:
    return (-test.flakiness, -test.failure_count, test.classname, test.name)


def analyze_runs(runs: list[str | bytes] | tuple[str | bytes, ...]) -> FlakinessReport:
    """Aggregate ordered CI runs, oldest first, into a ranked report.

    At least one run is required; runs may consist of empty suites.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of ``str``/``bytes``.
        ValueError: if ``runs`` is empty.
        UnsafeXMLError: if a run declares a DOCTYPE or ENTITY.
        JUnitParseError: if a run is not a valid report.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not runs:
        raise ValueError("runs must not be empty")
    collapsed = [_collapse(parse_junit_xml(run)) for run in runs]

    tests: list[TestTriage] = []
    skipped_only: list[tuple[str, str]] = []
    for key in sorted(set().union(*collapsed)):
        history = [run.get(key, (None, None)) for run in collapsed]
        outcomes = tuple(status for status, _ in history)
        if PASSED not in outcomes and FAILED not in outcomes:
            skipped_only.append(key)
            continue
        durations = tuple(time for _, time in history if time is not None)
        tests.append(TestTriage(*key, outcomes, durations))
    return FlakinessReport(
        len(runs), tuple(sorted(tests, key=_rank_key)), tuple(skipped_only)
    )


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration in plain notation without trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Rates are ``"numerator/denominator"`` strings and ``duration_p95`` is a
    decimal string of seconds or ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "flakiness": _fraction(test.flakiness),
                "failure_count": test.failure_count,
                "pass_count": test.pass_count,
                "skip_count": test.skip_count,
                "pass_rate": _fraction(test.pass_rate),
                "duration_p95": _seconds(test.duration_p95),
                "outcomes": list(test.outcomes),
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape text so it stays inert inside one Markdown table cell."""
    return "".join(
        "\\" + char
        if char in _MARKDOWN_SPECIAL
        else char
        if char.isprintable()
        else char.encode("unicode_escape").decode("ascii")
        for char in text
    )


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table, plus any never-executed tests.

    A report without tests yields the table header only.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Passes | Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1):
        p95 = _seconds(test.duration_p95)
        cells = (
            str(rank),
            _cell(test.classname),
            _cell(test.name),
            test.classification,
            _fraction(test.flakiness),
            str(test.failure_count),
            str(test.pass_count),
            str(test.skip_count),
            _fraction(test.pass_rate),
            "-" if p95 is None else p95,
        )
        lines.append("| " + " | ".join(cells) + " |")
    if report.skipped_only:
        lines += ["", "## Never executed", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

:func:`classify_runs` takes one XML document per run, oldest first, and
:func:`render_json` / :func:`render_markdown` turn the result into triage
tables.

Outcomes
    A ``<testcase>`` with ``<failure>``, ``<error>``, ``<rerunFailure>`` or
    ``<rerunError>`` failed; otherwise one with ``<skipped>`` was skipped;
    otherwise it passed.  A pass carrying ``<flakyFailure>``/``<flakyError>``
    (Surefire retries) is a *retried* pass.  A test is identified by its exact
    ``(classname, name)`` pair.  Repeats of one test within a run are merged:
    any failure makes the run failed, a mix of pass and failure marks it
    retried, and the durations of the executed repeats are added.

Classification (skipped and absent runs are ignored)
    ``flaky``: any retried run, or mixed outcomes other than the next one
    (this includes a failure that was later fixed).
    ``newly_regressed``: one or more passes followed only by failures.
    ``stable_pass`` / ``stable_fail``: every executed run passed / failed.
    Tests that never executed have no classification and are listed apart.

Metrics
    The pass rate is an exact :class:`~fractions.Fraction` of executed runs.
    The p95 duration uses the nearest-rank method over executed runs that
    report a ``time``.  Flakiness is the number of pass/fail changes between
    consecutive executed runs plus the number of retried runs, and is zero for
    tests not classified ``flaky``.  Ranking is by flakiness, then failure
    count (both descending), then classname and name.

Deliberate limits
    Input is decoded ``str`` only.  Any DOCTYPE (and therefore any ENTITY
    declaration) is rejected.  The root must be ``<testsuites>`` or
    ``<testsuite>``; test cases are read from those elements at any nesting
    depth, and XML namespaces are ignored.  ``time`` is a non-negative decimal
    number of seconds (exponent of at most three digits), no greater than
    :data:`MAX_DURATION_SECONDS`, with at most :data:`MAX_DECIMAL_PLACES`
    decimal places; thousands separators are not accepted.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_DECIMAL_PLACES = 100

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_TIME_RE = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
_MARKDOWN_RE = re.compile(r"([\\`*_\[\]|~])")


class JUnitParseError(ValueError):
    """A report is empty, malformed or not a JUnit document."""


class UnsafeXMLError(JUnitParseError):
    """A report declares a DOCTYPE, and so might define entities."""


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identifier."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("name must not be blank")


def _check_duration(duration: Decimal) -> None:
    """Raise ``ValueError`` unless ``duration`` is within the documented limits."""
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")
    if duration.as_tuple().exponent < -MAX_DECIMAL_PLACES:
        raise ValueError("duration has too many decimal places")


@dataclass(frozen=True)
class CaseResult:
    """One test's result in one run.

    ``classname`` may be empty; ``duration`` is ``None`` when not reported.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, ``outcome`` is unknown, a result
            other than a pass or failure is ``retried``, or ``duration`` is
            out of range.
    """

    classname: str
    name: str
    outcome: str
    retried: bool = False
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in (PASSED, FAILED, SKIPPED):
            raise ValueError("unknown outcome")
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")
        if self.retried and self.outcome == SKIPPED:
            raise ValueError("a skipped result cannot be retried")
        if self.duration is not None:
            if not isinstance(self.duration, Decimal):
                raise TypeError("duration must be a Decimal or None")
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestHistory:
    """One test's results across runs, oldest first, at most one per run.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, ``observations`` is empty, or an
            observation belongs to another test.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    observations: tuple[CaseResult, ...]

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.observations, tuple) or not all(
            isinstance(item, CaseResult) for item in self.observations
        ):
            raise TypeError("observations must be a tuple of CaseResult")
        if not self.observations:
            raise ValueError("observations must not be empty")
        identity = (self.classname, self.name)
        if any((o.classname, o.name) != identity for o in self.observations):
            raise ValueError("observation belongs to another test")

    @property
    def _executed(self) -> list[CaseResult]:
        return [o for o in self.observations if o.outcome != SKIPPED]

    @property
    def passes(self) -> int:
        """Number of runs that passed."""
        return sum(o.outcome == PASSED for o in self.observations)

    @property
    def failures(self) -> int:
        """Number of runs that failed."""
        return sum(o.outcome == FAILED for o in self.observations)

    @property
    def skipped(self) -> int:
        """Number of runs that skipped the test."""
        return sum(o.outcome == SKIPPED for o in self.observations)

    @property
    def classification(self) -> str | None:
        """The class of the test, or ``None`` if it never executed."""
        executed = self._executed
        if not executed:
            return None
        if any(o.retried for o in executed):
            return FLAKY
        outcomes = [o.outcome for o in executed]
        if FAILED not in outcomes:
            return STABLE_PASS
        if PASSED not in outcomes:
            return STABLE_FAIL
        if PASSED not in outcomes[outcomes.index(FAILED) :]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> int:
        """Outcome changes plus retried runs; zero unless classified flaky."""
        if self.classification != FLAKY:
            return 0
        executed = self._executed
        changes = sum(a.outcome != b.outcome for a, b in zip(executed, executed[1:]))
        return changes + sum(o.retried for o in executed)

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed runs that passed, or ``None``."""
        executed = len(self._executed)
        return Fraction(self.passes, executed) if executed else None

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile of executed durations, or ``None``."""
        durations = sorted(
            o.duration for o in self._executed if o.duration is not None
        )
        if not durations:
            return None
        return durations[(95 * len(durations) + 99) // 100 - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """The histories of every test seen in ``run_count`` runs.

    ``tests`` may be empty, because runs can consist of empty suites.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is below one, a test is listed twice, or a
            history has more observations than there are runs.
    """

    run_count: int
    tests: tuple[TestHistory, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(item, TestHistory) for item in self.tests
        ):
            raise TypeError("tests must be a tuple of TestHistory")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("a test is listed more than once")
        if any(len(t.observations) > self.run_count for t in self.tests):
            raise ValueError("a test has more observations than there are runs")

    @property
    def ranked(self) -> tuple[TestHistory, ...]:
        """Classified tests in triage order."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is not None),
                key=lambda t: (-t.flakiness, -t.failures, t.classname, t.name),
            )
        )

    @property
    def skipped_only(self) -> tuple[TestHistory, ...]:
        """Tests that never executed, sorted by identifier."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is None),
                key=lambda t: (t.classname, t.name),
            )
        )


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_doctype(*_args: object) -> None:
    """Expat handler that stops at the start of any DOCTYPE declaration."""
    raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")


def _parse_root(text: str) -> ET.Element:
    """Parse ``text``, refusing a DOCTYPE before ElementTree sees it."""
    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = _reject_doctype
    try:
        guard.Parse(text, True)
        return ET.fromstring(text)
    except UnsafeXMLError:
        raise
    except (expat.ExpatError, ET.ParseError, UnicodeError):
        # The cause is dropped so that report content never reaches messages.
        raise JUnitParseError("malformed JUnit XML") from None


def _parse_time(value: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to seconds."""
    if value is None:
        return None
    text = value.strip()
    if not _TIME_RE.fullmatch(text):
        raise JUnitParseError("testcase time is not a non-negative decimal")
    duration = Decimal(text)
    try:
        _check_duration(duration)
    except ValueError as exc:
        raise JUnitParseError(f"testcase time: {exc}") from None
    return duration


def _parse_case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        outcome=outcome,
        retried=outcome == PASSED and bool(tags & _FLAKY_TAGS),
        duration=_parse_time(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into results in document order.

    A suite without test cases yields an empty tuple.  Empty or blank text is
    not a report and is rejected.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document declares a DOCTYPE.
        JUnitParseError: if the text is blank or malformed, the root is not a
            test suite, or a test case has no name or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitParseError("empty JUnit XML")
    root = _parse_root(text)
    if _local_name(root.tag) not in _SUITE_TAGS:
        raise JUnitParseError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    stack = [root]
    while stack:
        element = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_parse_case(element))
        elif tag in _SUITE_TAGS:
            stack.extend(reversed(element))
    return tuple(cases)


def _merge(results: list[CaseResult]) -> CaseResult:
    """Combine the repeats of one test within one run."""
    outcomes = {r.outcome for r in results}
    outcome = next(o for o in (FAILED, PASSED, SKIPPED) if o in outcomes)
    durations = [
        r.duration
        for r in results
        if r.duration is not None and (r.outcome != SKIPPED or outcome == SKIPPED)
    ]
    with localcontext() as context:
        context.prec = 2 * MAX_DECIMAL_PLACES
        total = sum(durations, Decimal(0)) if durations else None
    mixed = {PASSED, FAILED} <= outcomes
    try:
        return CaseResult(
            classname=results[0].classname,
            name=results[0].name,
            outcome=outcome,
            retried=mixed or any(r.retried for r in results),
            duration=total,
        )
    except ValueError as exc:
        raise JUnitParseError(f"repeated testcase: {exc}") from None


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports of CI runs, ordered oldest first.

    At least one run is required.  Runs made only of empty suites are accepted
    and contribute no tests.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings (a single string
            or an unordered collection is rejected).
        UnsafeXMLError: if a report declares a DOCTYPE.
        JUnitParseError: if a report is invalid (see :func:`parse_junit_xml`),
            or the summed time of a repeated test is out of range.
        ValueError: if ``runs`` is empty.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of XML strings")
    if not runs:
        raise ValueError("runs must not be empty")

    histories: dict[tuple[str, str], list[CaseResult]] = {}
    for xml_text in runs:
        in_run: dict[tuple[str, str], list[CaseResult]] = {}
        for case in parse_junit_xml(xml_text):
            in_run.setdefault((case.classname, case.name), []).append(case)
        for identity, results in in_run.items():
            histories.setdefault(identity, []).append(_merge(results))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(
            TestHistory(classname, name, tuple(observations))
            for (classname, name), observations in sorted(histories.items())
        ),
    )


def _format_duration(duration: Decimal | None) -> str | None:
    """Format seconds in plain notation without trailing zeros."""
    if duration is None:
        return None
    if duration == 0:
        return "0"
    text = format(duration, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _format_rate(rate: Fraction) -> str:
    """Format a pass rate as ``numerator/denominator`` in lowest terms."""
    return f"{rate.numerator}/{rate.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and a trailing newline.

    ``tests`` is in triage order.  Pass rates and durations are strings so
    that they stay exact.  A report without tests gives empty lists.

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
                "flakiness": test.flakiness,
                "failures": test.failures,
                "passes": test.passes,
                "skipped": test.skipped,
                "pass_rate": _format_rate(test.pass_rate),
                "duration_p95_seconds": _format_duration(test.duration_p95),
            }
            for rank, test in enumerate(report.ranked, start=1)
        ],
        "skipped_only": [
            {"classname": t.classname, "name": t.name, "skipped": t.skipped}
            for t in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text safe inside one Markdown table cell."""
    text = _CONTROL_RE.sub(" ", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MARKDOWN_RE.sub(r"\\\1", text)


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as Markdown triage tables with a trailing newline.

    A report without executed tests says so instead of showing an empty table.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = ["# Flaky test triage", "", f"Runs: {report.run_count}", ""]
    if report.ranked:
        lines += [
            "| Rank | Class | Test | Classification | Flakiness | Failures "
            "| Pass rate | p95 (s) |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.ranked, start=1):
            duration = _format_duration(test.duration_p95)
            lines.append(
                f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
                f"| {test.classification} | {test.flakiness} | {test.failures} "
                f"| {_format_rate(test.pass_rate)} "
                f"| {'-' if duration is None else duration} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += [
            "",
            "## Never executed",
            "",
            "| Class | Test | Skipped runs |",
            "| --- | --- | ---: |",
        ]
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} | {t.skipped} |"
            for t in report.skipped_only
        ]
    return "\n".join(lines) + "\n"

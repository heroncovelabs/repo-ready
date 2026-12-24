"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`analyze_junit_runs` takes the JUnit XML reports of several CI runs,
oldest first, and :func:`render_json` / :func:`render_markdown` turn the result
into triage tables.

A test is identified by its exact ``(classname, name)`` pair.  Within one run,
repeated cases of a test collapse to one outcome: ``failed`` if any failed,
else ``passed`` if any passed, else ``skipped``.  Skipped outcomes and runs
that do not contain the test are ignored when classifying the remaining
(executed) outcomes:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, including failures followed by passes.

Tests that were only ever skipped cannot be classified and are listed
separately.  The pass rate is the exact fraction of executed runs that passed.
The flakiness score of a ``flaky`` test is the exact fraction of adjacent
executed runs whose outcome changed; it is zero for every other category.
The duration p95 is the nearest-rank 95th percentile of the ``time`` values of
all non-skipped cases, or absent when none was reported.

Deliberate limits:

- Reports must be already-decoded ``str`` (not ``bytes`` or file paths).
- DOCTYPE and ENTITY declarations are always rejected.
- The root must be ``<testsuites>`` or ``<testsuite>``; namespaces are ignored.
  Suites may nest, and ``<testcase>`` must be a direct child of a suite.
- ``time`` is a non-negative decimal number of seconds, optionally with an
  exponent of at most two digits, at most :data:`MAX_TIME_CHARS` characters and
  at most :data:`MAX_DURATION_SECONDS`.  Signs and thousands separators are
  rejected.
- Vendor retry elements such as ``<flakyFailure>`` or ``<rerunFailure>`` are
  ignored; only ``<failure>``, ``<error>`` and ``<skipped>`` set the outcome.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_TIME_CHARS = 64
MAX_DURATION_SECONDS = Decimal("1000000000")

_OUTCOMES = (PASSED, FAILED, SKIPPED)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_XML_SPACE = " \t\r\n"
_TIME_RE = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")


class JUnitParseError(ValueError):
    """A report is empty, unsafe, malformed or not a valid JUnit document."""


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be empty or blank")


def _check_duration(duration: object) -> None:
    """Validate one duration in seconds."""
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal")
    if (
        not duration.is_finite()
        or duration.is_signed()
        or duration > MAX_DURATION_SECONDS
    ):
        raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``classname`` may be empty.  ``duration`` is ``None`` when no ``time`` was
    reported.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, the outcome is unknown or the
            duration is out of range.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _OUTCOMES:
            raise ValueError("unknown outcome")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestTriage:
    """The history of one classifiable test across runs.

    ``outcomes`` holds one entry per run containing the test, oldest first, and
    must include at least one executed (non-skipped) outcome.  ``durations``
    may be empty, meaning no timing was reported.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, an outcome is unknown, nothing was
            executed or a duration is out of range.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str, ...]
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcomes, tuple) or not isinstance(
            self.durations, tuple
        ):
            raise TypeError("outcomes and durations must be tuples")
        if not all(isinstance(outcome, str) for outcome in self.outcomes):
            raise TypeError("outcomes must be str")
        if any(outcome not in _OUTCOMES for outcome in self.outcomes):
            raise ValueError("unknown outcome")
        if not self._executed:
            raise ValueError("outcomes must include a passed or failed entry")
        for duration in self.durations:
            _check_duration(duration)

    @property
    def _executed(self) -> tuple[str, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome != SKIPPED)

    @property
    def category(self) -> str:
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
    def passes(self) -> int:
        """Number of runs in which the test passed."""
        return self.outcomes.count(PASSED)

    @property
    def failures(self) -> int:
        """Number of runs in which the test failed."""
        return self.outcomes.count(FAILED)

    @property
    def skips(self) -> int:
        """Number of runs in which the test was skipped."""
        return self.outcomes.count(SKIPPED)

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.passes + self.failures)

    @property
    def flakiness(self) -> Fraction:
        """Exact outcome-change rate for flaky tests, otherwise zero."""
        if self.category != FLAKY:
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
    """Aggregated result of several runs.

    ``tests`` are the classifiable tests and ``unclassified`` the
    ``(classname, name)`` pairs that were only ever skipped.  Both may be empty
    (all suites empty).  :func:`analyze_junit_runs` returns them ranked; the
    renderers rank them again, so construction order does not matter.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is below one, a name is blank, a test is
            listed twice or has more outcomes than there are runs.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    unclassified: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(
            self.unclassified, tuple
        ):
            raise TypeError("tests and unclassified must be tuples")
        keys: list[tuple[str, str]] = []
        for test in self.tests:
            if not isinstance(test, TestTriage):
                raise TypeError("tests must contain TestTriage items")
            if len(test.outcomes) > self.run_count:
                raise ValueError("a test has more outcomes than there are runs")
            keys.append((test.classname, test.name))
        for key in self.unclassified:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("unclassified must contain (classname, name) tuples")
            _check_identity(*key)
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("a test is listed more than once")


def _reject_declarations(text: str) -> None:
    """Refuse a DOCTYPE or ENTITY declaration in the document prolog.

    XML only allows these before the root element, after whitespace, comments
    and processing instructions; anywhere else the parser itself rejects them.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in _XML_SPACE:
            position += 1
        if text.startswith("<?", position):
            closer, start = "?>", position + 2
        elif text.startswith("<!--", position):
            closer, start = "-->", position + 4
        else:
            break
        end = text.find(closer, start)
        if end < 0:
            return  # unterminated: the parser reports it
        position = end + len(closer)
    if text.startswith(("<!DOCTYPE", "<!ENTITY"), position):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not supported")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(value: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to exact seconds."""
    if value is None:
        return None
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(value):
        raise JUnitParseError("testcase has an invalid time attribute")
    duration = Decimal(value)
    if duration > MAX_DURATION_SECONDS:
        raise JUnitParseError("testcase time is out of range")
    return duration


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase is missing a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & {"failure", "error"}:
        outcome = FAILED
    elif SKIPPED in tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        element.get("classname", ""),
        name,
        outcome,
        _parse_time(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its cases, in document order.

    One leading byte-order mark is allowed; more are rejected.  A document with empty suites yields
    an empty tuple, but empty or blank text is not a document and is rejected.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitParseError: if the text is empty, declares a DOCTYPE or ENTITY,
            is not well-formed, or is not a valid JUnit document.  The message
            never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitParseError("JUnit XML is empty")
    # Expat would skip a second byte-order mark and process a DTD behind it,
    # where the prolog scan below could not see it.
    if text.startswith(_BOM):
        raise JUnitParseError("JUnit XML has more than one byte-order mark")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitParseError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    stack = [(root, "")]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            if parent != "testsuite":
                raise JUnitParseError("testcase must be a child of testsuite")
            cases.append(_case_result(element))
        stack.extend((child, tag) for child in reversed(element))
    return tuple(cases)


def _rank_key(test: TestTriage) -> tuple[Fraction, int, str, str]:
    """Most flaky first, then most failures, then identity."""
    return (-test.flakiness, -test.failures, test.classname, test.name)


def analyze_junit_runs(runs: list[str] | tuple[str, ...]) -> FlakinessReport:
    """Aggregate ordered CI runs (one XML report each, oldest first).

    Individual runs may contain only empty suites, but at least one run is
    required.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of strings.
        ValueError: if ``runs`` is empty.
        JUnitParseError: if any report is invalid; the message names the
            zero-based run index.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple of str")
    if not runs:
        raise ValueError("runs must not be empty")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a str")

    history: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, xml_text in enumerate(runs):
        try:
            cases = parse_junit_xml(xml_text)
        except JUnitParseError as exc:
            raise JUnitParseError(f"run {index}: {exc}") from None
        in_run: dict[tuple[str, str], set[str]] = {}
        for case in cases:
            key = (case.classname, case.name)
            in_run.setdefault(key, set()).add(case.outcome)
            timings = durations.setdefault(key, [])
            if case.outcome != SKIPPED and case.duration is not None:
                timings.append(case.duration)
        for key, seen in in_run.items():
            outcome = next(o for o in (FAILED, PASSED, SKIPPED) if o in seen)
            history.setdefault(key, []).append(outcome)

    tests: list[TestTriage] = []
    unclassified: list[tuple[str, str]] = []
    for key, outcomes in history.items():
        if all(outcome == SKIPPED for outcome in outcomes):
            unclassified.append(key)
        else:
            tests.append(TestTriage(*key, tuple(outcomes), tuple(durations[key])))
    return FlakinessReport(
        len(runs),
        tuple(sorted(tests, key=_rank_key)),
        tuple(sorted(unclassified)),
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format exact seconds without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: FlakinessReport) -> str:
    """Render the triage table as sorted-key JSON ending in a newline.

    ``tests`` are listed by rank.  Ratios are ``"n/d"`` strings and
    ``duration_p95`` is a decimal string of seconds or ``null``, so no value is
    rounded.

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
                "category": test.category,
                "flakiness": _ratio(test.flakiness),
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": _ratio(test.pass_rate),
                "duration_p95": _seconds(test.duration_p95),
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1)
        ],
        "unclassified": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.unclassified)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe inside a Markdown table cell or list item."""
    text = _CONTROL_RE.sub(" ", text)
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown ending in a newline.

    Control characters in names become spaces and Markdown/HTML syntax is
    escaped.  A missing p95 is shown as ``-``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = ["# Flaky test triage", "", f"Runs analyzed: {report.run_count}", ""]
    if report.tests:
        lines += [
            "| Rank | Class | Test | Category | Flakiness | Failures "
            "| Passes | Skips | Pass rate | p95 (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1):
            p95 = _seconds(test.duration_p95)
            cells = (
                str(rank),
                _cell(test.classname),
                _cell(test.name),
                _cell(test.category),
                _ratio(test.flakiness),
                str(test.failures),
                str(test.passes),
                str(test.skips),
                _ratio(test.pass_rate),
                "-" if p95 is None else p95,
            )
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("No executed tests.")
    if report.unclassified:
        lines += ["", "## Unclassified (only skipped)", ""]
        lines += [
            f"- class: {_cell(classname)}; test: {_cell(name)}"
            for classname, name in sorted(report.unclassified)
        ]
    return "\n".join(lines) + "\n"

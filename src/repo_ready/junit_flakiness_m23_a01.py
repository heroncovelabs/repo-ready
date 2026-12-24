"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_run`` reads one CI run's JUnit XML report, ``analyze_runs``
aggregates an ordered (oldest first) sequence of reports, and ``to_json`` and
``to_markdown`` render the ranked triage table.

Accepted format: a ``<testsuites>`` or ``<testsuite>`` root, arbitrarily nested
suites, namespaced tags, ``<failure>``/``<error>``/``<skipped>`` children,
Surefire ``<flakyFailure>``/``<flakyError>``/``<rerunFailure>``/
``<rerunError>`` retries, and GoogleTest ``status="notrun"`` or
``result="skipped|suppressed"`` markers. ``<testsuites/>`` and
``<testsuite/>`` are valid empty runs. A failure takes precedence over a skip.

A test is identified by ``(classname, name)``; when ``classname`` is absent or
empty, the nearest suite's name is used instead. Repeated test cases in one run
count as separate attempts in document order.

Classification uses executed (non-skipped) attempts only:

- ``stable_pass``: every attempt passed;
- ``stable_fail``: every attempt failed;
- ``newly_regressed``: passes followed only by failures, with no run that both
  passed and failed;
- ``flaky``: any other mix, including fail-then-pass (recovered) histories.

Tests that never executed are listed in ``skipped_only`` and not classified.
The pass rate is passed/executed attempts. The flakiness score is 0 unless the
test is flaky, otherwise pass/fail flips divided by (executed - 1). The p95
duration is the nearest-rank percentile of the ``time`` values of executed test
cases (retry element times are ignored).

Deliberate limits: input is ``str`` only (decode files first); any DOCTYPE,
ENTITY or other ``<!`` declaration before the root element is rejected; a
report is at most ``MAX_XML_CHARS`` characters; at most ``MAX_RUNS`` runs are
analysed; ``time`` is a non-negative decimal (optional exponent, no thousands
separators) of at most ``MAX_TIME_CHARS`` characters and at most
``MAX_DURATION_SECONDS``. Error messages never include document content.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"

MAX_XML_CHARS = 16 * 1024 * 1024
MAX_RUNS = 1000
MAX_TIME_CHARS = 64
MAX_DURATION_SECONDS = Decimal("1000000000")

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_FAILURE_TAGS = ("failure", "error")
_FLAKY_TAGS = ("flakyFailure", "flakyError")
_RERUN_TAGS = ("rerunFailure", "rerunError")


class JUnitParseError(ValueError):
    """A report is empty, too large, malformed or not JUnit XML."""


class UnsafeXMLError(JUnitParseError):
    """A report carries a DOCTYPE, ENTITY or other markup declaration."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``; ``attempts`` is empty when the test was skipped."""

    classname: str
    name: str
    attempts: tuple[str, ...]
    duration: Decimal | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history of one executed test.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is out of range or inconsistent with the others.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_key((self.classname, self.name))
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        for count in (self.passed, self.failed, self.skipped, self.flips):
            if type(count) is not int:
                raise TypeError("counts must be int")
            if count < 0:
                raise ValueError("counts must not be negative")
        if self.duration_p95 is not None:
            if not isinstance(self.duration_p95, Decimal):
                raise TypeError("duration_p95 must be a Decimal or None")
            _check_duration(self.duration_p95)
        mixed = self.passed > 0 and self.failed > 0
        valid = {
            STABLE_PASS: self.passed > 0 and self.failed == 0 and self.flips == 0,
            STABLE_FAIL: self.failed > 0 and self.passed == 0 and self.flips == 0,
            FLAKY: mixed and 1 <= self.flips < self.passed + self.failed,
            NEWLY_REGRESSED: mixed and self.flips == 1,
        }
        if not valid.get(self.classification, False):
            raise ValueError("classification is unknown or contradicts the counts")

    @property
    def test_id(self) -> str:
        """``classname.name``, or ``name`` when there is no class."""
        return _test_id((self.classname, self.name))

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed attempts that passed."""
        return Fraction(self.passed, self.passed + self.failed)

    @property
    def flakiness(self) -> Fraction:
        """Exact flakiness score between 0 and 1."""
        if self.classification != FLAKY:
            return Fraction(0)
        return Fraction(self.flips, self.passed + self.failed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` holds executed tests; ``skipped_only`` holds ``(classname, name)``
    keys of tests that never executed. Both may be empty (empty suites).

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is out of range, a key is blank or a test
            appears more than once.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError("run_count is out of range")
        if not isinstance(self.tests, tuple) or not isinstance(self.skipped_only, tuple):
            raise TypeError("tests and skipped_only must be tuples")
        if not all(isinstance(test, TestTriage) for test in self.tests):
            raise TypeError("tests must contain only TestTriage items")
        for key in self.skipped_only:
            _check_key(key)
        keys = [(t.classname, t.name) for t in self.tests] + list(self.skipped_only)
        if len(keys) != len(set(keys)):
            raise ValueError("a test appears more than once")


def _check_key(key: object) -> None:
    """Validate a ``(classname, name)`` pair."""
    if not (
        isinstance(key, tuple)
        and len(key) == 2
        and all(isinstance(part, str) for part in key)
    ):
        raise TypeError("a test key must be a (str, str) tuple")
    if not key[1].strip():
        raise ValueError("a test name must not be blank")


def _check_duration(value: Decimal) -> None:
    if not value.is_finite() or value.is_signed() or value > MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


def _test_id(key: tuple[str, str]) -> str:
    return ".".join(part for part in key if part)


def _reject_declarations(text: str) -> None:
    """Reject any ``<!`` declaration in the prolog before the parser sees it.

    A DOCTYPE (and so any ENTITY definition) is only legal there, after
    whitespace, comments and processing instructions.
    """
    position = 0
    while position < len(text):
        # Expat swallows a byte order mark, so it must not hide a declaration.
        if text[position].isspace() or text[position] == _BOM:
            position += 1
            continue
        for opening, closing in (("<!--", "-->"), ("<?", "?>")):
            if text.startswith(opening, position):
                end = text.find(closing, position + len(opening))
                if end < 0:
                    return  # unterminated: the parser reports it
                position = end + len(closing)
                break
        else:
            if text.startswith("<!", position):
                raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
            return


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute; an absent attribute gives ``None``."""
    if raw is None:
        return None
    text = raw.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise JUnitParseError("testcase time is not a valid non-negative decimal")
    value = Decimal(text)
    if value > MAX_DURATION_SECONDS:
        raise JUnitParseError("testcase time exceeds the maximum duration")
    return value


def _case_result(element: ET.Element, suite_name: str) -> CaseResult:
    """Turn one ``<testcase>`` element into a :class:`CaseResult`."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = [_local_name(child.tag) for child in element]
    if "testcase" in tags or "testsuite" in tags:
        raise JUnitParseError("testcase must not contain tests or suites")
    failed = any(tag in _FAILURE_TAGS for tag in tags)
    flaky = sum(tag in _FLAKY_TAGS for tag in tags)
    reruns = sum(tag in _RERUN_TAGS for tag in tags)
    skipped = (
        "skipped" in tags
        or element.get("status") == "notrun"
        or element.get("result") in ("skipped", "suppressed")
    )
    if (flaky and (failed or skipped)) or (reruns and not failed):
        raise JUnitParseError("testcase has contradictory outcome elements")

    if failed:
        attempts = (FAILED,) * (reruns + 1)
    elif skipped:
        attempts = ()
    else:
        attempts = (FAILED,) * flaky + (PASSED,)
    return CaseResult(
        classname=element.get("classname") or suite_name,
        name=name,
        attempts=attempts,
        duration=_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    An empty suite gives an empty tuple; an empty or blank string is an error.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document has a DOCTYPE or ENTITY declaration.
        JUnitParseError: if the input is blank, too large, malformed, not
            JUnit XML, or a test case is invalid.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if len(xml_text) > MAX_XML_CHARS:
        raise JUnitParseError("JUnit XML is too large")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitParseError("JUnit XML is empty")
    _reject_declarations(text)
    if text.startswith(_BOM):
        raise JUnitParseError("JUnit XML has more than one byte order mark")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError, LookupError):
        raise JUnitParseError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    results: list[CaseResult] = []
    # (element, parent tag, nearest suite name); a stack avoids recursion limits.
    stack: list[tuple[ET.Element, str, str]] = [(root, "", "")]
    while stack:
        element, parent, suite_name = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            if parent != "testsuite":
                raise JUnitParseError("testcase must be a direct child of testsuite")
            results.append(_case_result(element, suite_name))
            continue
        if tag == "testsuite":
            if parent not in ("", "testsuites", "testsuite"):
                raise JUnitParseError("testsuite is in an invalid position")
            suite_name = element.get("name", "")
        stack.extend((child, tag, suite_name) for child in reversed(element))
    return tuple(results)


def _triage(
    key: tuple[str, str],
    runs: list[list[str]],
    skipped: int,
    durations: list[Decimal],
) -> TestTriage:
    """Classify one test from its per-run attempts, oldest run first."""
    attempts = [attempt for run in runs for attempt in run]
    passed = attempts.count(PASSED)
    failed = attempts.count(FAILED)
    flips = sum(a != b for a, b in zip(attempts, attempts[1:]))
    if not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif (
        flips == 1
        and attempts[0] == PASSED
        and all(len(set(run)) == 1 for run in runs)
    ):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    p95 = None
    if durations:
        rank = (95 * len(durations) + 99) // 100  # ceil(0.95 * n)
        p95 = sorted(durations)[rank - 1]
    return TestTriage(*key, classification, passed, failed, skipped, flips, p95)


def _rank_key(test: TestTriage) -> tuple[Fraction, int, str, str, str]:
    return (-test.flakiness, -test.failed, test.test_id, test.classname, test.name)


def analyze_runs(runs: list[str] | tuple[str, ...]) -> FlakinessReport:
    """Aggregate JUnit XML reports of CI runs, given oldest first.

    Tests are ranked by flakiness score, then failure count (both descending),
    then identifier. A test absent from a run contributes nothing for it.
    Runs with empty suites are allowed; an empty sequence of runs is not.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of strings.
        ValueError: if there are no runs or more than ``MAX_RUNS``.
        UnsafeXMLError: if a report has a DOCTYPE or ENTITY declaration.
        JUnitParseError: if a report is invalid (see :func:`parse_junit_run`).
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple of str")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a str")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must contain between 1 and {MAX_RUNS} reports")

    history: dict[tuple[str, str], dict[int, list[str]]] = {}
    skips: dict[tuple[str, str], int] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, xml_text in enumerate(runs):
        for case in parse_junit_run(xml_text):
            key = (case.classname, case.name)
            per_run = history.setdefault(key, {})
            if not case.attempts:
                skips[key] = skips.get(key, 0) + 1
                continue
            per_run.setdefault(index, []).extend(case.attempts)
            if case.duration is not None:
                durations.setdefault(key, []).append(case.duration)

    tests = [
        _triage(key, list(per_run.values()), skips.get(key, 0), durations.get(key, []))
        for key, per_run in history.items()
        if per_run
    ]
    skipped_only = sorted(
        (key for key, per_run in history.items() if not per_run),
        key=lambda key: (_test_id(key), key),
    )
    return FlakinessReport(
        len(runs), tuple(sorted(tests, key=_rank_key)), tuple(skipped_only)
    )


def _ratio(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Canonical plain-notation form of a duration (``1.50`` gives ``1.5``)."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def to_json(report: FlakinessReport) -> str:
    """Render a report as deterministic JSON with sorted keys.

    Rates are exact ``"numerator/denominator"`` strings, durations are decimal
    strings or ``null``, and ``tests`` is in rank order.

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
                "flakiness": _ratio(test.flakiness),
                "pass_rate": _ratio(test.pass_rate),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "duration_p95": _seconds(test.duration_p95),
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank_key), start=1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(
                report.skipped_only, key=lambda key: (_test_id(key), key)
            )
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe inside one Markdown table cell."""
    text = "".join(char if char.isprintable() else " " for char in text)
    text = re.sub(r"([\\`*_\[\]|])", r"\\\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a ranked Markdown triage table.

    A report with no executed tests gives a header-only table. Never-executed
    tests are listed below the table.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Flakiness | Failures | Passes "
        "| Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank_key), start=1):
        p95 = _seconds(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.test_id)} | {test.classification} "
            f"| {_ratio(test.flakiness)} | {test.failed} | {test.passed} "
            f"| {test.skipped} | {_ratio(test.pass_rate)} "
            f"| {'-' if p95 is None else p95} |"
        )
    if report.skipped_only:
        lines += ["", "## Never executed (skipped only)", ""]
        lines += [
            f"- {_cell(_test_id(key))}"
            for key in sorted(report.skipped_only, key=lambda k: (_test_id(k), k))
        ]
    return "\n".join(lines) + "\n"

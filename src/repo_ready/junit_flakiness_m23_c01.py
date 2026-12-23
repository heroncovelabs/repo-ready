"""Parse multiple JUnit XML runs and classify flaky tests deterministically.

Call :func:`analyze_runs` with one XML document per CI run, oldest first, then
:func:`render_json` or :func:`render_markdown`.

Attempts: each ``<testcase>`` is one attempt (``<failure>``/``<error>`` fail
it; ``<skipped>`` or ``status="notrun"``/``"disabled"`` skip it).  Surefire
``<flakyFailure>``/``<flakyError>`` add failed attempts before the passing one,
and ``<rerunFailure>``/``<rerunError>`` add failed attempts after a failed one.
Repeated ``<testcase>`` entries for one test in a run are retries, in document
order.

Classification uses executed (not skipped) attempts; runs where a test is
absent or only skipped are ignored:

- ``stable_pass`` / ``stable_fail``: every attempt passed / failed;
- ``newly_regressed``: whole runs passed, then whole runs failed up to the
  latest run that executed the test (one failing run is enough);
- ``flaky``: any other mix, including a recovery (fail then pass) and a run
  that both passed and failed.

Tests never executed get no classification and are listed as ``skipped_only``.

The pass rate is the exact fraction ``passed / (passed + failed)`` attempts.
The flakiness score of a flaky test is the fraction of consecutive attempts
whose outcome changed; it is zero for other classes.  Rows are ranked by
flakiness (descending), failures (descending), class name, then test name.
The duration p95 is the nearest-rank 95th percentile of the ``time``
attributes of executed ``<testcase>`` elements, or ``None`` if there are none.

Deliberate limits: a test is identified by ``(classname, name)`` only, not by
suite; documents are ``str`` of at most :data:`MAX_XML_CHARS` characters; at
most :data:`MAX_RUNS` runs; ``time`` is a non-negative ASCII decimal (optional
exponent, no thousands separators) of at most :data:`MAX_DURATION_CHARS`
characters and :data:`MAX_DURATION_SECONDS` seconds.  DOCTYPE and ENTITY
declarations are always rejected.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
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
SKIPPED = "skipped"

MAX_XML_CHARS = 10_000_000
MAX_RUNS = 1000
MAX_DURATION_CHARS = 32
MAX_DURATION_SECONDS = 10**9

# Comments, CDATA and processing instructions are consumed (even unterminated,
# which keeps the scan linear) so that only real declarations are captured.
_DECLARATION_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)"
    r"|(<!DOCTYPE|<!ENTITY)",
    re.DOTALL,
)
_DURATION_RE = re.compile(
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"
)
_MARKDOWN_SPECIAL = frozenset("\\`*_[]<>|&~!#")


class JUnitError(ValueError):
    """A JUnit document or report value is malformed or out of range."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element: its attempts in order and its duration."""

    classname: str
    name: str
    attempts: tuple[str, ...]
    duration: Decimal | None


@dataclass(frozen=True)
class CaseStats:
    """Aggregated history of one executed test.

    Raises:
        TypeError: if a field has the wrong type.
        JUnitError: if a field is empty, out of range or inconsistent.
    """

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if self.classification not in CLASSIFICATIONS:
            raise JUnitError("unknown classification")
        for count in (self.passed, self.failed, self.skipped):
            if type(count) is not int:
                raise TypeError("counts must be int")
            if count < 0:
                raise JUnitError("counts must not be negative")
        expected = {
            STABLE_PASS: (True, False),
            STABLE_FAIL: (False, True),
        }.get(self.classification, (True, True))
        if (self.passed > 0, self.failed > 0) != expected:
            raise JUnitError("counts do not match the classification")
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        if self.classification == FLAKY:
            valid = 0 < self.flakiness <= 1
        else:
            valid = self.flakiness == 0
        if not valid:
            raise JUnitError("flakiness is out of range")
        p95 = self.duration_p95
        if p95 is not None:
            if not isinstance(p95, Decimal):
                raise TypeError("duration_p95 must be a Decimal or None")
            if not p95.is_finite() or not 0 <= p95 <= MAX_DURATION_SECONDS:
                raise JUnitError("duration_p95 is out of range")

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed attempts that passed."""
        return Fraction(self.passed, self.passed + self.failed)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is in rank order; ``skipped_only`` holds sorted
    ``(classname, name)`` pairs.  Both may be empty (empty suites).

    Raises:
        TypeError: if a field has the wrong type.
        JUnitError: if ``run_count`` is out of range, an identity is blank or
            a test is listed twice.
    """

    run_count: int
    tests: tuple[CaseStats, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise JUnitError("run_count is out of range")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(item, CaseStats) for item in self.tests
        ):
            raise TypeError("tests must be a tuple of CaseStats")
        if not isinstance(self.skipped_only, tuple) or not all(
            isinstance(key, tuple) and len(key) == 2 for key in self.skipped_only
        ):
            raise TypeError("skipped_only must be a tuple of pairs")
        for key in self.skipped_only:
            _check_identity(*key)
        keys = [(t.classname, t.name) for t in self.tests]
        keys.extend(self.skipped_only)
        if len(set(keys)) != len(keys):
            raise JUnitError("a test is listed more than once")


def _check_identity(classname: object, name: object) -> None:
    """Validate a test identity; ``classname`` may be empty."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise JUnitError("test name must not be blank")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> Decimal | None:
    """Parse a ``time`` attribute."""
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_DURATION_CHARS or not _DURATION_RE.fullmatch(text):
        raise JUnitError("invalid testcase time")
    duration = Decimal(text)
    if duration > MAX_DURATION_SECONDS:
        raise JUnitError("testcase time is out of range")
    return duration


def _case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name")
    if name is None:
        raise JUnitError("testcase without a name")
    classname = element.get("classname", "")
    _check_identity(classname, name)

    tags = [_local_name(child.tag) for child in element]
    failed = "failure" in tags or "error" in tags
    flaky = sum(tag in ("flakyFailure", "flakyError") for tag in tags)
    reruns = sum(tag in ("rerunFailure", "rerunError") for tag in tags)
    skipped = "skipped" in tags or element.get("status") in ("notrun", "disabled")
    if (flaky and (failed or skipped)) or (reruns and not failed):
        raise JUnitError("testcase has contradictory outcome elements")

    if failed:
        attempts = (FAILED,) * (1 + reruns)
    elif skipped:
        attempts = (SKIPPED,)
    else:
        attempts = (FAILED,) * flaky + (PASSED,)
    duration = _duration(element.get("time"))
    return CaseResult(classname, name, attempts, duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its test cases, in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites may nest and
    XML namespaces are ignored.  A suite without test cases is accepted and
    yields an empty tuple; an empty or blank string is rejected.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitError: if the input is too long, declares a DOCTYPE or ENTITY, is
            not well-formed, or is not valid JUnit.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if len(xml_text) > MAX_XML_CHARS:
        raise JUnitError("JUnit XML is too large")
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise JUnitError("JUnit XML is empty")
    if any(match.group(1) for match in _DECLARATION_RE.finditer(text)):
        raise JUnitError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeError):
        raise JUnitError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    # An explicit stack keeps document order without a recursion limit.
    stack = [(child, _local_name(root.tag)) for child in reversed(root)]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase" and parent == "testsuite":
            cases.append(_case(element))
            nested = element.iter()
            next(nested)  # skip the testcase itself
        elif tag == "testsuite" and parent in ("testsuites", "testsuite"):
            stack.extend((child, tag) for child in reversed(element))
            continue
        else:
            nested = element.iter()
        if any(
            _local_name(item.tag) in ("testsuites", "testsuite", "testcase")
            for item in nested
        ):
            raise JUnitError("misplaced testsuite or testcase element")
    return tuple(cases)


def _stats(
    key: tuple[str, str],
    runs: list[list[str]],
    skipped: int,
    durations: list[Decimal],
) -> CaseStats:
    """Aggregate the executed attempts of one test, grouped by run."""
    attempts = [status for run in runs for status in run]
    passed = attempts.count(PASSED)
    failed = attempts.count(FAILED)
    changes = sum(a != b for a, b in zip(attempts, attempts[1:]))
    flakiness = Fraction(0)
    if not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif (
        changes == 1
        and attempts[0] == PASSED
        and all(len(set(run)) == 1 for run in runs)
    ):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
        flakiness = Fraction(changes, len(attempts) - 1)
    p95 = None
    if durations:
        rank = (95 * len(durations) + 99) // 100  # integer ceiling
        p95 = sorted(durations)[rank - 1]
    return CaseStats(*key, classification, passed, failed, skipped, flakiness, p95)


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered CI runs, one JUnit XML document each, oldest first.

    ``runs`` must hold between 1 and :data:`MAX_RUNS` documents.  Documents
    with empty suites are accepted.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of strings.
        JUnitError: if ``runs`` is empty or too long, or a document is invalid
            (the message gives its 1-based run number).
    """
    if not isinstance(runs, (list, tuple)) or not all(
        isinstance(run, str) for run in runs
    ):
        raise TypeError("runs must be a list or tuple of str")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise JUnitError(f"runs must hold 1 to {MAX_RUNS} documents")

    history: dict[tuple[str, str], list[list[str]]] = {}
    skips: dict[tuple[str, str], int] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for number, document in enumerate(runs, start=1):
        try:
            cases = parse_junit_xml(document)
        except JUnitError as exc:
            raise JUnitError(f"run {number}: {exc}") from None
        current: dict[tuple[str, str], list[str]] = {}
        for case in cases:
            key = (case.classname, case.name)
            executed = current.setdefault(key, [])
            if case.attempts == (SKIPPED,):
                skips[key] = skips.get(key, 0) + 1
                continue
            executed.extend(case.attempts)
            if case.duration is not None:
                durations.setdefault(key, []).append(case.duration)
        for key, attempts in current.items():
            grouped = history.setdefault(key, [])
            if attempts:
                grouped.append(attempts)

    tests = [
        _stats(key, grouped, skips.get(key, 0), durations.get(key, []))
        for key, grouped in history.items()
        if grouped
    ]
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(k for k, grouped in history.items() if not grouped)),
    )


def _rank_key(stats: CaseStats) -> tuple[Fraction, int, str, str]:
    """Sort key: most flaky, then most failures, then identity."""
    return (-stats.flakiness, -stats.failed, stats.classname, stats.name)


def _fraction(value: Fraction) -> str:
    """Format a fraction exactly as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render a report as deterministic JSON with sorted keys.

    ``tests`` is in rank order; fractions and durations are exact strings.  A
    report without tests renders empty lists.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
        "tests": [
            {
                "classification": item.classification,
                "classname": item.classname,
                "duration_p95": None
                if item.duration_p95 is None
                else format(item.duration_p95, "f"),
                "failed": item.failed,
                "flakiness": _fraction(item.flakiness),
                "name": item.name,
                "pass_rate": _fraction(item.pass_rate),
                "passed": item.passed,
                "skipped": item.skipped,
            }
            for item in sorted(report.tests, key=_rank_key)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    pieces = []
    for char in text:
        if not char.isprintable():
            pieces.append(f"\\\\u{ord(char):04x}")
        elif char in _MARKDOWN_SPECIAL:
            pieces.append("\\" + char)
        else:
            pieces.append(char)
    return "".join(pieces)


def render_markdown(report: FlakinessReport) -> str:
    """Render a report as a ranked Markdown triage table.

    A report without tests renders the table header only.  Tests that were
    only ever skipped are listed in a second table.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "| Rank | Class | Test | Classification | Flakiness | Failed | Passed "
        "| Skipped | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, item in enumerate(sorted(report.tests, key=_rank_key), start=1):
        p95 = "-" if item.duration_p95 is None else format(item.duration_p95, "f")
        lines.append(
            f"| {rank} | {_cell(item.classname)} | {_cell(item.name)} "
            f"| {item.classification} | {_fraction(item.flakiness)} "
            f"| {item.failed} | {item.passed} | {item.skipped} "
            f"| {_fraction(item.pass_rate)} | {p95} |"
        )
    if report.skipped_only:
        lines.extend(["", "| Skipped only: class | Test |", "| --- | --- |"])
        lines.extend(
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        )
    return "\n".join(lines) + "\n"

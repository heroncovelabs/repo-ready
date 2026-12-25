"""Parse JUnit XML from ordered CI runs and triage flaky tests deterministically.

Accepted format
    A ``<testsuites>`` or ``<testsuite>`` root, with suites nested to any depth
    and ``<testcase>`` elements directly inside a ``<testsuite>``.  XML
    namespaces are ignored.  ``<failure>``, ``<error>``, ``<rerunFailure>`` and
    ``<rerunError>`` mean failed; ``<skipped>`` (or a ``status`` of ``notrun``,
    ``skipped`` or ``disabled``) means skipped; anything else passed.  A passing
    case with ``<flakyFailure>`` or ``<flakyError>`` failed and then passed on
    retry.  ``time`` is optional seconds, plain, exponent or comma-grouped, from
    0 to :data:`MAX_DURATION_SECONDS`, rounded half-even to microseconds.

Deliberate limits
    Documents are accepted as ``str`` only (decode files first; any declared
    encoding is then ignored).  Any DOCTYPE or ENTITY declaration is rejected.
    A test is identified by its exact ``(classname, name)`` pair; suite names
    and file attributes are not part of the identity.

Classification (over runs in the given order, skipped runs ignored)
    - ``flaky``: a run both failed and passed the test (retry or repeated
      entry), or outcomes changed in any way other than the one below;
    - ``newly_regressed``: one or more passes followed only by failures;
    - ``stable_pass`` / ``stable_fail``: every executed run passed / failed.

    A test that was failing and now passes is therefore ``flaky``.  Tests that
    never executed have no pass rate and are listed as ``skipped_only``.

A run counts as failed if any entry for the test failed in it.  The p95 is the
nearest-rank percentile of every timed, non-skipped entry.  Flakiness is zero
unless a test is ``flaky``; then it is the share of adjacent outcomes that
differ.  Tests rank by flakiness, then failed runs (both descending), then
classname and name.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_OUTCOMES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_MICROSECOND = Decimal("0.000001")
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError"})
_SKIPPED_STATUSES = frozenset({"notrun", "skipped", "disabled"})
_TIME_RE = re.compile(
    r"\+?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_MARKDOWN_SPECIAL = frozenset("\\`*_[]<>|&#~")


class JUnitError(ValueError):
    """A document is empty, unsafe, malformed or not valid JUnit XML."""


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be empty")


def _check_duration(value: object) -> None:
    """Validate an optional duration in seconds."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


def _check_count(label: str, value: object) -> None:
    """Validate a non-negative integer count."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry.

    ``classname`` may be empty.  ``retried_failure`` is only allowed for a
    passed case.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty, unknown or out of range.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None = None
    retried_failure: bool = False

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _OUTCOMES:
            raise ValueError("unknown outcome")
        _check_duration(self.duration)
        if not isinstance(self.retried_failure, bool):
            raise TypeError("retried_failure must be a bool")
        if self.retried_failure and self.outcome != PASSED:
            raise ValueError("retried_failure requires a passed outcome")


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one executed test; counts are numbers of runs.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty, out of range, or the counts do not fit
            the classification.
    """

    __test__ = False  # not a pytest test class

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
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        for label in ("passed", "failed", "skipped"):
            _check_count(label, getattr(self, label))
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness must be between 0 and 1")
        _check_duration(self.duration_p95)
        fits = {
            STABLE_PASS: self.passed > 0 and self.failed == 0,
            STABLE_FAIL: self.failed > 0 and self.passed == 0,
            NEWLY_REGRESSED: self.passed > 0 and self.failed > 0,
            FLAKY: self.passed + self.failed > 0,
        }
        if not fits[self.classification]:
            raise ValueError("counts do not fit the classification")

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.passed + self.failed)


@dataclass(frozen=True)
class TriageReport:
    """Result of :func:`aggregate_runs`.

    ``tests`` and ``skipped_only`` may be empty (runs with empty suites).

    Raises:
        TypeError: if a field or entry has the wrong type.
        ValueError: if ``run_count`` is below 1, a test appears twice, a name
            is empty, or a test covers more runs than ``run_count``.
    """

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_count("run_count", self.run_count)
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(
            self.skipped_only, tuple
        ):
            raise TypeError("tests and skipped_only must be tuples")
        keys: list[tuple[str, str]] = []
        for stats in self.tests:
            if not isinstance(stats, TestStats):
                raise TypeError("tests entries must be TestStats")
            if stats.passed + stats.failed + stats.skipped > self.run_count:
                raise ValueError("a test covers more runs than run_count")
            keys.append((stats.classname, stats.name))
        for key in self.skipped_only:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("skipped_only entries must be (classname, name)")
            _check_identity(*key)
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("a test appears more than once")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_declarations(text: str) -> None:
    """Reject DOCTYPE/ENTITY declarations found in the XML prolog.

    A declaration is only legal in the prolog, so later occurrences are either
    inert text (comments, CDATA) or a well-formedness error.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<?", position):
            opener, closer = "<?", "?>"
        elif text.startswith("<!--", position):
            opener, closer = "<!--", "-->"
        elif text.startswith("<!", position):
            raise JUnitError("DOCTYPE and ENTITY declarations are not allowed")
        else:
            return
        end = text.find(closer, position + len(opener))
        if end < 0:
            return  # unterminated: the XML parser reports it
        position = end + len(closer)


def _parse_duration(raw: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to seconds."""
    if raw is None:
        return None
    text = raw.strip()
    if not _TIME_RE.fullmatch(text):
        raise JUnitError("testcase time is not a non-negative number")
    try:
        value = Decimal(text.replace(",", ""))
        if not 0 <= value <= MAX_DURATION_SECONDS:
            raise JUnitError("testcase time is out of range")
        return value.quantize(_MICROSECOND, rounding=ROUND_HALF_EVEN)
    except ArithmeticError:
        raise JUnitError("testcase time is out of range") from None


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name") or ""
    if not name.strip():
        raise JUnitError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in tags or element.get("status") in _SKIPPED_STATUSES:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        classname=element.get("classname") or "",
        name=name,
        outcome=outcome,
        duration=_parse_duration(element.get("time")),
        retried_failure=outcome == PASSED and bool(tags & _RETRY_TAGS),
    )


def _testcases(root: ET.Element) -> Iterator[ET.Element]:
    """Yield ``<testcase>`` elements in document order, without recursion."""
    stack = [(root, "")]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            if parent != "testsuite":
                raise JUnitError("testcase outside a testsuite")
            yield element
            continue
        if tag == "testsuites" and parent:
            raise JUnitError("testsuites is only allowed as the root")
        if tag in ("testsuite", "testsuites"):
            stack.extend((child, tag) for child in reversed(element))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    A document with empty suites yields an empty tuple; empty text is an error.

    Raises:
        TypeError: if ``xml_text`` is not a str.
        JUnitError: if the text is empty, declares a DOCTYPE or ENTITY, is not
            well-formed, or violates the format in the module docstring.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise JUnitError("JUnit XML is empty")
    if text.startswith("\ufeff"):
        # expat would skip a second BOM and so see past the prolog check.
        raise JUnitError("malformed JUnit XML: repeated byte-order mark")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError, LookupError):
        raise JUnitError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuite", "testsuites"):
        raise JUnitError("root element must be testsuite or testsuites")
    return tuple(_case_result(element) for element in _testcases(root))


@dataclass
class _History:
    """Mutable per-test accumulator."""

    outcomes: list[str]  # one per executed run
    signals: list[str]  # like outcomes, with in-run retries expanded
    durations: list[Decimal]
    skipped: int = 0
    retried: bool = False

    def add_run(self, cases: list[CaseResult]) -> None:
        """Fold the entries one run holds for this test into the history."""
        seen = {case.outcome for case in cases}
        self.durations.extend(
            case.duration
            for case in cases
            if case.outcome != SKIPPED and case.duration is not None
        )
        if seen == {SKIPPED}:
            self.skipped += 1
            return
        outcome = FAILED if FAILED in seen else PASSED
        self.outcomes.append(outcome)
        if {PASSED, FAILED} <= seen or any(case.retried_failure for case in cases):
            self.retried = True
            self.signals.extend((FAILED, PASSED))
        else:
            self.signals.append(outcome)


def _classify(history: _History) -> str:
    """Classify a test with at least one executed run."""
    outcomes = history.outcomes
    if history.retried:
        return FLAKY
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if PASSED not in outcomes[outcomes.index(FAILED) :]:
        return NEWLY_REGRESSED
    return FLAKY


def _stats(key: tuple[str, str], history: _History) -> TestStats:
    """Build the statistics of an executed test."""
    classification = _classify(history)
    flakiness = Fraction(0)
    if classification == FLAKY:
        signals = history.signals
        flips = sum(a != b for a, b in zip(signals, signals[1:]))
        flakiness = Fraction(flips, len(signals) - 1)
    p95 = None
    if history.durations:
        ordered = sorted(history.durations)
        p95 = ordered[(95 * len(ordered) + 99) // 100 - 1]
    return TestStats(
        classname=key[0],
        name=key[1],
        classification=classification,
        passed=history.outcomes.count(PASSED),
        failed=history.outcomes.count(FAILED),
        skipped=history.skipped,
        flakiness=flakiness,
        duration_p95=p95,
    )


def _rank_key(stats: TestStats) -> tuple[Fraction, int, str, str]:
    """Sort key: most flaky first, then most failures, then identity."""
    return (-stats.flakiness, -stats.failed, stats.classname, stats.name)


def aggregate_runs(runs: list[str] | tuple[str, ...]) -> TriageReport:
    """Aggregate JUnit XML documents, one per CI run, oldest first.

    ``runs`` must hold at least one document.  A run with empty suites is
    allowed and simply contributes no outcomes.

    Raises:
        TypeError: if ``runs`` is not a list or tuple, or an item is not a str.
        ValueError: if ``runs`` is empty.
        JUnitError: if a document is invalid; the message gives its position.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not runs:
        raise ValueError("runs must not be empty")
    histories: dict[tuple[str, str], _History] = {}
    for number, document in enumerate(runs, start=1):
        if not isinstance(document, str):
            raise TypeError(f"run {number} must be a str")
        try:
            cases = parse_junit_xml(document)
        except JUnitError as exc:
            raise JUnitError(f"run {number}: {exc}") from None
        grouped: dict[tuple[str, str], list[CaseResult]] = {}
        for case in cases:
            grouped.setdefault((case.classname, case.name), []).append(case)
        for key, entries in grouped.items():
            histories.setdefault(key, _History([], [], [])).add_run(entries)
    tests = [_stats(key, item) for key, item in histories.items() if item.outcomes]
    return TriageReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(
            sorted(key for key, item in histories.items() if not item.outcomes)
        ),
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction exactly, always with a denominator."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration with microsecond precision."""
    if value is None:
        return None
    return f"{value.quantize(_MICROSECOND, rounding=ROUND_HALF_EVEN).copy_abs():f}"


def render_json(report: TriageReport) -> str:
    """Render the report as JSON with sorted keys and ranked ``tests``.

    Pass rates and flakiness are exact ``"n/d"`` strings; p95 is a decimal
    string in seconds, or null when no entry was timed.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": item.classname,
                "name": item.name,
                "classification": item.classification,
                "flakiness": _ratio(item.flakiness),
                "failed": item.failed,
                "passed": item.passed,
                "skipped": item.skipped,
                "pass_rate": _ratio(item.pass_rate),
                "duration_p95": _seconds(item.duration_p95),
            }
            for rank, item in enumerate(sorted(report.tests, key=_rank_key), 1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe inside one Markdown table cell."""
    printable = "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in text
    )
    return "".join(
        "\\" + char if char in _MARKDOWN_SPECIAL else char for char in printable
    )


def render_markdown(report: TriageReport) -> str:
    """Render the report as a ranked Markdown triage table.

    Never-executed tests follow in a second table.  Test names are escaped.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = ["# Flaky test triage", "", f"Runs analysed: {report.run_count}", ""]
    if report.tests:
        lines.append(
            "| Rank | Class | Test | Classification | Flakiness | Failed "
            "| Passed | Skipped | Pass rate | p95 (s) |"
        )
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
        for rank, item in enumerate(sorted(report.tests, key=_rank_key), 1):
            lines.append(
                f"| {rank} | {_cell(item.classname)} | {_cell(item.name)} "
                f"| {item.classification} | {_ratio(item.flakiness)} "
                f"| {item.failed} | {item.passed} | {item.skipped} "
                f"| {_ratio(item.pass_rate)} "
                f"| {_seconds(item.duration_p95) or '-'} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test |", "|---|---|"]
        lines += [
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

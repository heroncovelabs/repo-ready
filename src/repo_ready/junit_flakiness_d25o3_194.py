"""Parse JUnit XML from ordered CI runs and triage flaky tests.

:func:`aggregate_runs` takes one JUnit XML document per CI run, oldest first,
and returns a :class:`TriageReport` that :func:`render_json` and
:func:`render_markdown` turn into deterministic output.

Parsing
    The root must be ``<testsuites>`` or ``<testsuite>`` (suites may nest) and
    every ``<testcase>`` must be a direct child of a ``<testsuite>``. XML
    namespaces are ignored. Any DOCTYPE or ENTITY declaration is rejected before
    the XML parser sees the document. ``bytes`` may use any text encoding known
    to Python, detected from a BOM, UTF-16/32 byte layout or the XML
    declaration (default UTF-8). A case is failed with a ``<failure>`` or
    ``<error>`` child, skipped with a ``<skipped>`` child or a ``notrun``,
    ``skipped`` or ``suppressed`` ``status``/``result`` attribute, else passed.
    ``<flakyFailure>``/``<flakyError>`` (Surefire reruns) mark a case retried.

Identity
    A test is identified by ``(classname, name)``; suite names are ignored.
    Repeated entries within one run are merged: failed if any failed, else
    passed if any passed, else skipped. Durations of executed entries are
    summed, and a pass together with a failure counts as a retry.

Classification (skipped runs are ignored)
    ``flaky``: any retry, or mixed outcomes other than the next one (this
    includes a failure that was later fixed). ``newly_regressed``: one or more
    passes followed only by failures. ``stable_pass`` / ``stable_fail``: every
    executed run passed / failed. Tests never executed get no category and are
    listed in ``skipped_only``.

Metrics
    ``pass_rate`` is the exact fraction of executed runs that passed.
    ``flakiness`` is zero unless the test is flaky, else
    ``(outcome changes + retried runs) / (executed - 1 + retried runs)``.
    ``duration_p95`` is the nearest-rank 95th percentile of per-run durations.

Deliberate limits
    A ``time`` must be a non-negative decimal (exponent and thousands commas
    allowed) no larger than :data:`MAX_DURATION_SECONDS`; it is rounded to
    nanoseconds. Document size and the number of runs are not limited.
"""

from __future__ import annotations

import codecs
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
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
CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_NANOSECOND = Decimal("0.000000001")
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
# Comments, CDATA and processing instructions are consumed whole (to the end of
# the text if unterminated) so that only real markup declarations are captured.
_DECLARATION_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)"
    r"|(<!DOCTYPE|<!ENTITY)",
    re.DOTALL,
)
_ENCODING_RE = re.compile(
    rb"\A<\?xml[^>]*?\sencoding\s*=\s*[\"']([A-Za-z][A-Za-z0-9._-]*)[\"']"
)
# Order matters: the UTF-32 LE BOM starts with the UTF-16 LE BOM.
_PREFIX_ENCODINGS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
    (b"\x00\x00\x00<", "utf-32-be"),
    (b"<\x00\x00\x00", "utf-32-le"),
    (b"\x00<", "utf-16-be"),
    (b"<\x00", "utf-16-le"),
)
_MARKDOWN_ESCAPES = str.maketrans(
    {
        **{char: "\\" + char for char in "\\`*_[]|~"},
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
    }
)


class JUnitParseError(ValueError):
    """A document is empty, unsafe, malformed or not a JUnit XML report."""


def _check_names(classname: object, name: object) -> None:
    """Validate the two halves of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("name must not be blank")


def _check_duration(value: object) -> None:
    """Validate an optional duration in seconds."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


def _check_count(label: str, value: object, minimum: int = 0) -> None:
    """Validate an integer counter."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an int")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` entry.

    ``classname`` may be empty. Raises ``TypeError`` for wrongly typed fields
    and ``ValueError`` for a blank name, unknown status or bad duration.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    status: str
    duration: Decimal | None = None
    retried: bool = False

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        if not isinstance(self.status, str) or not isinstance(self.retried, bool):
            raise TypeError("status must be a str and retried a bool")
        if self.status not in (PASSED, FAILED, SKIPPED):
            raise ValueError("unknown status")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestSummary:
    """Aggregate of one executed test across runs.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for a
    blank name, unknown category, negative counter, no executed run, flakiness
    outside ``[0, 1]`` or a bad duration.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    category: str
    passes: int
    failures: int
    skips: int
    flakiness: Fraction
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        if not isinstance(self.category, str):
            raise TypeError("category must be a str")
        if self.category not in CATEGORIES:
            raise ValueError("unknown category")
        for label in ("passes", "failures", "skips"):
            _check_count(label, getattr(self, label))
        if self.passes + self.failures == 0:
            raise ValueError("a summary needs at least one executed run")
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness must be between 0 and 1")
        _check_duration(self.duration_p95)

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.passes + self.failures)


@dataclass(frozen=True)
class TriageReport:
    """Result of :func:`aggregate_runs`.

    ``tests`` is in rank order; ``skipped_only`` holds sorted
    ``(classname, name)`` pairs. Both may be empty (empty suites). Raises
    ``TypeError`` for wrongly typed fields and ``ValueError`` for fewer than
    one run, duplicate tests or a test seen in more runs than ``total_runs``.
    """

    total_runs: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_count("total_runs", self.total_runs, 1)
        if not isinstance(self.tests, tuple) or not isinstance(self.skipped_only, tuple):
            raise TypeError("tests and skipped_only must be tuples")
        keys: list[tuple[str, str]] = []
        for test in self.tests:
            if not isinstance(test, TestSummary):
                raise TypeError("tests must contain TestSummary objects")
            if test.passes + test.failures + test.skips > self.total_runs:
                raise ValueError("a test was seen in more runs than total_runs")
            keys.append((test.classname, test.name))
        for key in self.skipped_only:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("skipped_only must contain (classname, name) tuples")
            _check_names(*key)
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate test in report")


def _decode(document: str | bytes) -> str:
    """Return the document as text, rejecting undecodable or empty input."""
    if isinstance(document, bytes):
        for prefix, encoding in _PREFIX_ENCODINGS:
            if document.startswith(prefix):
                break
        else:
            match = _ENCODING_RE.match(document)
            encoding = match.group(1).decode("ascii") if match else "utf-8"
        try:
            text = document.decode(encoding)
        except (LookupError, ValueError):
            raise JUnitParseError("document cannot be decoded") from None
    elif isinstance(document, str):
        text = document
    else:
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    text = text.removeprefix("\ufeff")
    if not text.strip():
        raise JUnitParseError("document is empty")
    return text


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute."""
    if raw is None:
        return None
    text = raw.strip()
    if not _TIME_RE.fullmatch(text):
        raise JUnitParseError("testcase time is not a non-negative decimal")
    try:
        value = Decimal(text.replace(",", ""))
        _check_duration(value)
        return value.quantize(_NANOSECOND, rounding=ROUND_HALF_EVEN)
    except (ArithmeticError, ValueError):
        raise JUnitParseError("testcase time is out of range") from None


def _case(element: ET.Element) -> TestCaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    children = {_local_name(child.tag) for child in element}
    markers = {element.get("status"), element.get("result")}
    if children & {"failure", "error"}:
        status = FAILED
    elif "skipped" in children or markers & {"notrun", "skipped", "suppressed"}:
        status = SKIPPED
    else:
        status = PASSED
    return TestCaseResult(
        classname=element.get("classname", ""),
        name=name,
        status=status,
        duration=_duration(element.get("time")),
        retried=bool(children & {"flakyFailure", "flakyError"}),
    )


def parse_junit_xml(document: str | bytes) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML document into its test cases, in document order.

    A report with empty suites yields an empty tuple; an empty document is an
    error.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        JUnitParseError: if it is empty, undecodable, declares a DOCTYPE or
            ENTITY, is not well-formed, or is not a valid JUnit report. The
            message never includes document content.
    """
    text = _decode(document)
    if any(match.group(1) for match in _DECLARATION_RE.finditer(text)):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitParseError("malformed XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    cases: list[TestCaseResult] = []
    stack = [root]
    while stack:
        element = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_case(element))
            continue
        allowed = ("testsuite", "testcase") if tag == "testsuite" else ("testsuite",)
        stack.extend(
            child for child in reversed(element) if _local_name(child.tag) in allowed
        )
    if len(cases) != sum(_local_name(item.tag) == "testcase" for item in root.iter()):
        raise JUnitParseError("testcase outside of a testsuite")
    return tuple(cases)


def _merge(entries: list[TestCaseResult]) -> tuple[str, Decimal | None, bool]:
    """Merge one test's entries from a single run."""
    statuses = {entry.status for entry in entries}
    status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
    times = [
        entry.duration
        for entry in entries
        if entry.status != SKIPPED and entry.duration is not None
    ]
    total = sum(times, Decimal(0)) if times else None
    if total is not None and total > MAX_DURATION_SECONDS:
        raise JUnitParseError("summed testcase time is out of range")
    retried = {PASSED, FAILED} <= statuses or any(entry.retried for entry in entries)
    return status, total, retried


def _summarize(
    key: tuple[str, str], history: list[tuple[str, Decimal | None, bool]]
) -> TestSummary | None:
    """Classify one test, or return ``None`` if it was never executed."""
    executed = [item for item in history if item[0] != SKIPPED]
    if not executed:
        return None
    outcomes = [status for status, _, _ in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    retries = sum(retried for _, _, retried in executed)
    changes = sum(a != b for a, b in zip(outcomes, outcomes[1:]))
    if retries:
        category = FLAKY
    elif not failures:
        category = STABLE_PASS
    elif not passes:
        category = STABLE_FAIL
    elif changes == 1 and outcomes[-1] == FAILED:
        category = NEWLY_REGRESSED
    else:
        category = FLAKY
    flakiness = Fraction(0)
    if category == FLAKY:
        # Mixed outcomes or a retry guarantee a non-zero denominator.
        flakiness = Fraction(changes + retries, len(outcomes) - 1 + retries)
    times = sorted(time for _, time, _ in executed if time is not None)
    p95 = times[(95 * len(times) + 99) // 100 - 1] if times else None
    return TestSummary(
        classname=key[0],
        name=key[1],
        category=category,
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        flakiness=flakiness,
        duration_p95=p95,
    )


def _rank(test: TestSummary) -> tuple[Fraction, int, str, str]:
    """Sort key: most flaky, then most failures, then identity."""
    return (-test.flakiness, -test.failures, test.classname, test.name)


def aggregate_runs(runs: Sequence[str | bytes]) -> TriageReport:
    """Aggregate JUnit XML documents, one per CI run, ordered oldest first.

    A test absent from a run is not counted for that run.

    Raises:
        TypeError: if ``runs`` is not a sequence (a single ``str``/``bytes``
            is refused) or an item is neither ``str`` nor ``bytes``.
        ValueError: if ``runs`` is empty.
        JUnitParseError: if any document is invalid (see
            :func:`parse_junit_xml`); the message gives the run index.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of documents")
    if not runs:
        raise ValueError("runs must not be empty")

    histories: dict[tuple[str, str], list[tuple[str, Decimal | None, bool]]] = {}
    for index, document in enumerate(runs):
        grouped: dict[tuple[str, str], list[TestCaseResult]] = {}
        try:
            for case in parse_junit_xml(document):
                grouped.setdefault((case.classname, case.name), []).append(case)
            for key, entries in grouped.items():
                histories.setdefault(key, []).append(_merge(entries))
        except JUnitParseError as exc:
            raise JUnitParseError(f"run {index}: {exc}") from None

    summaries = {key: _summarize(key, history) for key, history in histories.items()}
    return TriageReport(
        total_runs=len(runs),
        tests=tuple(sorted((s for s in summaries.values() if s), key=_rank)),
        skipped_only=tuple(sorted(k for k, s in summaries.items() if s is None)),
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _check_report(report: object) -> None:
    """Require a :class:`TriageReport`."""
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")


def render_json(report: TriageReport) -> str:
    """Render a report as JSON with sorted keys and tests in rank order.

    Rates are ``"n/d"`` strings and durations are decimal strings or ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    _check_report(report)
    payload = {
        "total_runs": report.total_runs,
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "category": test.category,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": _ratio(test.pass_rate),
                "flakiness": _ratio(test.flakiness),
                "duration_p95": _seconds(test.duration_p95),
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank), 1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text safe inside a Markdown table cell."""
    printable = "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in text
    )
    return printable.translate(_MARKDOWN_ESCAPES)


def render_markdown(report: TriageReport) -> str:
    """Render a report as a ranked Markdown triage table.

    Never-executed tests follow in a second table; a report without any test
    has only the header rows.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    _check_report(report)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs: {report.total_runs}",
        "",
        "| Rank | Class | Test | Category | Flakiness | Failures | Passes "
        "| Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank), 1):
        duration = _seconds(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.category} | {_ratio(test.flakiness)} | {test.failures} "
            f"| {test.passes} | {test.skips} | {_ratio(test.pass_rate)} "
            f"| {'-' if duration is None else duration} |"
        )
    if report.skipped_only:
        lines += ["", "## Never executed", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

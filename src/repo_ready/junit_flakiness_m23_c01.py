"""Aggregate JUnit XML reports from ordered CI runs and triage flaky tests.

:func:`parse_junit_run` reads one report, :func:`classify_runs` combines the
reports of several runs (oldest first) and :func:`render_json` /
:func:`render_markdown` emit the triage table.

Accepted format: a ``<testsuites>`` or ``<testsuite>`` root, arbitrarily nested
suites, XML namespaces (ignored) and ``<testcase>`` elements directly inside a
suite.  ``<failure>``/``<error>`` mean failed; otherwise ``<skipped>`` or a
``status`` of ``notrun``, ``disabled`` or ``skipped`` means skipped; otherwise
passed.  Surefire ``<flakyFailure>``/``<flakyError>`` mark a pass that needed a
rerun.  Documents with a DOCTYPE (the only place entities can be declared) are
rejected.

A test is identified by ``classname.name`` (``name`` without a class).  Within
one run, several cases with the same identifier count as failed if any failed,
else passed if any passed, else skipped.  Skipped and absent runs are ignored
when classifying:

- ``flaky``: a run needed a rerun or both passed and failed, or the outcomes
  change in any way other than a single pass-to-fail step (recoveries too);
- ``newly_regressed``: one or more passes followed only by failures;
- ``stable_pass`` / ``stable_fail``: every executed run passed / failed.

Tests that never executed are listed separately as ``skipped_only``.

Pass rate is passed runs over executed runs.  Flakiness is zero unless a test
is flaky, when it is outcome changes over possible changes (a rerun or mixed
run counts as a fail followed by a pass).  p95 is the nearest-rank percentile
of the ``time`` values of all non-skipped cases.

Deliberate limits: suite count attributes are not checked against the cases; a
``<failure>`` or ``<error>`` directly on a suite is rejected, because it cannot
be attributed to a test; ``time`` is a non-negative decimal (optionally with
thousands separators or an exponent of at most three digits) no greater than
:data:`MAX_DURATION_SECONDS`.  Failure messages and captured output are dropped.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
RETRIED = "retried_pass"
MIXED = "mixed"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_CASE_STATUSES = (PASSED, FAILED, SKIPPED, RETRIED)
_HISTORY_STATUSES = (PASSED, FAILED, SKIPPED, RETRIED, MIXED, ABSENT)
_SKIP_ATTRIBUTES = frozenset({"notrun", "disabled", "skipped"})
_TIME_RE = re.compile(
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?",
    re.ASCII,
)
_LINE_BREAK_RE = re.compile("[\t\n\v\f\r\x85\u2028\u2029]")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE."""


def _check_identifier(value: object) -> None:
    """Require a non-blank string identifier."""
    if not isinstance(value, str):
        raise TypeError("test_id must be a str")
    if not value.strip():
        raise ValueError("test_id must not be blank")


def _check_duration(value: object) -> None:
    """Require a finite ``Decimal`` within the supported range."""
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``; ``duration`` is ``None`` when ``time`` is absent.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is blank, unknown or out of range.
    """

    test_id: str
    status: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identifier(self.test_id)
        if not isinstance(self.status, str):
            raise TypeError("status must be a str")
        if self.status not in _CASE_STATUSES:
            raise ValueError("unknown case status")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TriageEntry:
    """History of one executed test; every metric is derived from it.

    ``history`` holds one status per run, oldest first, and must contain at
    least one executed run.  ``durations`` may be empty (no timing data).

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if a value is blank, unknown, out of range or the history
            has no executed run.
    """

    test_id: str
    history: tuple[str, ...]
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        _check_identifier(self.test_id)
        if not isinstance(self.history, tuple) or not isinstance(self.durations, tuple):
            raise TypeError("history and durations must be tuples")
        for status in self.history:
            if not isinstance(status, str):
                raise TypeError("history items must be str")
            if status not in _HISTORY_STATUSES:
                raise ValueError("unknown history status")
        for duration in self.durations:
            _check_duration(duration)
        if not self._observations():
            raise ValueError("history has no executed run")

    def _observations(self) -> str:
        """Return the executed outcomes as a string of ``P`` and ``F``."""
        codes = {PASSED: "P", FAILED: "F", RETRIED: "FP", MIXED: "FP"}
        return "".join(codes.get(status, "") for status in self.history)

    @property
    def executed_runs(self) -> int:
        """Number of runs in which the test passed or failed."""
        return sum(s not in (SKIPPED, ABSENT) for s in self.history)

    @property
    def passed_runs(self) -> int:
        """Number of runs that ended in a pass."""
        return sum(s in (PASSED, RETRIED) for s in self.history)

    @property
    def failure_count(self) -> int:
        """Number of runs that ended in a failure."""
        return self.executed_runs - self.passed_runs

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed_runs, self.executed_runs)

    @property
    def classification(self) -> str:
        """One of the four classification constants."""
        seen = self._observations()
        if RETRIED not in self.history and MIXED not in self.history:
            if "F" not in seen:
                return STABLE_PASS
            if "P" not in seen:
                return STABLE_FAIL
            if "FP" not in seen:
                return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> Fraction:
        """Share of adjacent outcomes that differ; zero unless flaky."""
        if self.classification != FLAKY:
            return Fraction(0)
        seen = self._observations()
        changes = sum(a != b for a, b in zip(seen, seen[1:]))
        return Fraction(changes, len(seen) - 1)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile, or ``None`` without timing data."""
        if not self.durations:
            return None
        rank = (95 * len(self.durations) + 99) // 100
        return sorted(self.durations)[rank - 1]


def _rank_key(entry: TriageEntry) -> tuple[Fraction, int, str]:
    """Order by flakiness, then failure count (both descending), then id."""
    return (-entry.flakiness, -entry.failure_count, entry.test_id)


@dataclass(frozen=True)
class TriageReport:
    """Ranked triage of ``run_count`` runs.

    ``tests`` and ``skipped_only`` may be empty, since suites can be empty.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is below one, a history length differs
            from it, identifiers repeat or are blank, or ordering is wrong.
    """

    run_count: int
    tests: tuple[TriageEntry, ...]
    skipped_only: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if not isinstance(self.tests, tuple) or not isinstance(self.skipped_only, tuple):
            raise TypeError("tests and skipped_only must be tuples")
        if not all(isinstance(entry, TriageEntry) for entry in self.tests):
            raise TypeError("tests items must be TriageEntry")
        for test_id in self.skipped_only:
            _check_identifier(test_id)
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if any(len(entry.history) != self.run_count for entry in self.tests):
            raise ValueError("history length must equal run_count")
        ids = [entry.test_id for entry in self.tests] + list(self.skipped_only)
        if len(ids) != len(set(ids)):
            raise ValueError("test identifiers must be unique")
        if list(self.tests) != sorted(self.tests, key=_rank_key):
            raise ValueError("tests must be in rank order")
        if list(self.skipped_only) != sorted(self.skipped_only):
            raise ValueError("skipped_only must be sorted")


class _SafeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses any DOCTYPE, whatever the input encoding."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("JUnit XML with a DOCTYPE declaration is not supported")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_root(xml_text: str | bytes) -> ET.Element:
    """Parse a document safely, mapping every parser failure to ValueError."""
    if isinstance(xml_text, str):
        xml_text = xml_text.removeprefix("\ufeff")
    if not xml_text.strip():
        raise ValueError("JUnit XML is empty")
    parser = ET.XMLParser(target=_SafeTreeBuilder())
    try:
        parser.feed(xml_text)
        return parser.close()
    except UnsafeXMLError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (LookupError, ValueError):
        raise ValueError("JUnit XML has an unsupported or invalid encoding") from None


def _duration(raw: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to an exact ``Decimal``."""
    if raw is None:
        return None
    text = raw.strip()
    if not _TIME_RE.fullmatch(text):
        raise ValueError("testcase time is not a non-negative decimal")
    value = Decimal(text.replace(",", ""))
    _check_duration(value)
    return value


def _case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    classname = element.get("classname", "")
    if not name.strip():
        raise ValueError("testcase without a name")
    if classname and not classname.strip():
        raise ValueError("testcase with a blank classname")
    tags = {_local_name(child.tag) for child in element}
    failed = bool(tags & {"failure", "error"})
    if not failed and tags & {"rerunFailure", "rerunError"}:
        raise ValueError("testcase has a rerun failure without a final failure")
    if failed:
        status = FAILED
    elif "skipped" in tags or element.get("status", "").lower() in _SKIP_ATTRIBUTES:
        status = SKIPPED
    elif tags & {"flakyFailure", "flakyError"}:
        status = RETRIED
    else:
        status = PASSED
    test_id = f"{classname}.{name}" if classname else name
    return CaseResult(test_id, status, _duration(element.get("time")))


def parse_junit_run(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its cases, in document order.

    Empty input is rejected; a well-formed suite without cases returns ``()``.

    Raises:
        TypeError: if ``xml_text`` is not ``str`` or ``bytes``.
        UnsafeXMLError: if the document declares a DOCTYPE.
        ValueError: if the input is empty, malformed, not a JUnit report or
            holds an invalid testcase.  Messages never quote the document.
    """
    if not isinstance(xml_text, (str, bytes)):
        raise TypeError("xml_text must be str or bytes")
    root = _parse_root(xml_text)
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    # An explicit stack keeps document order without limiting nesting depth.
    stack = [root]
    while stack:
        element = stack.pop()
        kind = _local_name(element.tag)
        if kind == "testcase":
            cases.append(_case(element))
            continue
        children = []
        for child in element:
            tag = _local_name(child.tag)
            if tag == "testsuite":
                children.append(child)
            elif tag == "testcase":
                if kind != "testsuite":
                    raise ValueError("testcase outside a testsuite")
                children.append(child)
            elif tag in ("failure", "error"):
                raise ValueError("suite-level failure or error is not supported")
            elif any(_local_name(e.tag) == "testcase" for e in child.iter()):
                raise ValueError("testcase outside a testsuite")
        stack.extend(reversed(children))
    return tuple(cases)


def _run_status(statuses: set[str]) -> str:
    """Collapse the statuses of one test within one run."""
    if FAILED in statuses:
        return MIXED if statuses & {PASSED, RETRIED} else FAILED
    for status in (RETRIED, PASSED):
        if status in statuses:
            return status
    return SKIPPED


def classify_runs(runs: Sequence[str | bytes]) -> TriageReport:
    """Classify every test across JUnit reports ordered oldest run first.

    At least one run is required; a run may contain only empty suites.

    Raises:
        TypeError: if ``runs`` is not a non-string sequence of str/bytes.
        UnsafeXMLError: if any report declares a DOCTYPE.
        ValueError: if ``runs`` is empty or any report is invalid; the message
            names the zero-based run index.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of str or bytes reports")
    if not runs:
        raise ValueError("runs must not be empty")

    parsed: list[tuple[CaseResult, ...]] = []
    for index, report in enumerate(runs):
        try:
            parsed.append(parse_junit_run(report))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"run {index}: {exc}") from None

    histories: dict[str, list[str]] = {}
    durations: dict[str, list[Decimal]] = {}
    for index, cases in enumerate(parsed):
        statuses: dict[str, set[str]] = {}
        for case in cases:
            statuses.setdefault(case.test_id, set()).add(case.status)
            timings = durations.setdefault(case.test_id, [])
            if case.status != SKIPPED and case.duration is not None:
                timings.append(case.duration)
        for test_id, seen in statuses.items():
            history = histories.setdefault(test_id, [ABSENT] * len(parsed))
            history[index] = _run_status(seen)

    entries: list[TriageEntry] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        if set(history) <= {SKIPPED, ABSENT}:
            skipped_only.append(test_id)
        else:
            entries.append(
                TriageEntry(test_id, tuple(history), tuple(durations[test_id]))
            )
    return TriageReport(
        len(parsed),
        tuple(sorted(entries, key=_rank_key)),
        tuple(sorted(skipped_only)),
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: TriageReport) -> str:
    """Render a report as deterministic JSON ending in a newline.

    ``pass_rate`` is ``passed_runs/executed_runs`` (unreduced), ``flakiness``
    a reduced fraction and ``duration_p95`` a decimal string or ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": entry.classification,
                "duration_p95": _seconds(entry.duration_p95),
                "executed_runs": entry.executed_runs,
                "failure_count": entry.failure_count,
                "flakiness": _ratio(entry.flakiness),
                "history": list(entry.history),
                "pass_rate": f"{entry.passed_runs}/{entry.executed_runs}",
                "passed_runs": entry.passed_runs,
                "test_id": entry.test_id,
            }
            for entry in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape a test identifier for a Markdown table cell."""
    text = _LINE_BREAK_RE.sub(" ", text)
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(report: TriageReport) -> str:
    """Render a report as a deterministic Markdown table ending in a newline.

    A report without executed tests yields just the header rows.  Skipped-only
    tests follow in their own list.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = [
        "| Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in report.tests:
        p95 = _seconds(entry.duration_p95)
        lines.append(
            f"| {_cell(entry.test_id)} | {entry.classification} "
            f"| {_ratio(entry.flakiness)} | {entry.failure_count} "
            f"| {entry.passed_runs}/{entry.executed_runs} "
            f"| {'-' if p95 is None else p95} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped only:", ""]
        lines += [f"- {_cell(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"

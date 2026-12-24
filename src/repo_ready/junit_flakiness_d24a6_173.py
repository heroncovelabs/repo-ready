"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`analyze_runs` takes one JUnit XML document per CI run, oldest first,
and classifies every test that executed at least once as ``stable_pass``,
``stable_fail``, ``flaky`` or ``newly_regressed``.

Format handling:

- The root must be ``<testsuites>`` or ``<testsuite>``; suites may nest and
  XML namespaces are ignored.  Every ``<testcase>`` must be a direct child of
  a ``<testsuite>``.
- A test is identified by ``classname::name`` (just ``name`` without a class).
- ``<failure>``/``<error>`` mean failed, ``<skipped>`` (or a ``status`` or
  ``result`` attribute marking the case as not run) means skipped, and Surefire
  ``<flakyFailure>``/``<flakyError>`` mean passed after a failed attempt.
  ``<rerunFailure>``/``<rerunError>`` mean failed.
- A test repeated within a run is failed if any attempt failed, else passed if
  any attempt passed, else skipped.  Passing and failing in one run makes the
  run unstable.

Classification ignores skipped runs.  Any unstable run makes a test ``flaky``.
Otherwise all passes is ``stable_pass``, all failures is ``stable_fail``,
passes followed only by failures is ``newly_regressed``, and every other
sequence (including a failure that was later fixed) is ``flaky``.  Tests that
never executed are listed separately in ``never_executed``.

``pass_rate`` is passed runs over executed runs.  ``flakiness`` is zero unless
the test is flaky, in which case it is ``(transitions + unstable runs) /
(2 * executed runs - 1)``.  ``duration_p95`` is the nearest-rank 95th
percentile of the ``time`` of every non-skipped attempt.

Deliberate limits: one document per run (shard reports are not merged), at
most :data:`MAX_RUNS` runs, at most :data:`MAX_XML_LENGTH` characters or bytes
per document, and durations of at most :data:`MAX_DURATION_SECONDS` seconds
written in at most :data:`MAX_TIME_CHARS` characters.  Any DOCTYPE, and so any
ENTITY declaration, is rejected.  Failure messages and captured output are
never retained.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_RUNS = 1000
MAX_XML_LENGTH = 10_000_000
MAX_TIME_CHARS = 64
MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_STATUSES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_SUITE_TAGS = frozenset({"testsuite", "testsuites"})
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_NOT_RUN = frozenset({"notrun", "disabled", "skipped", "suppressed"})
# Plain or scientific notation, or comma-grouped thousands (older Surefire).
_TIME_RE = re.compile(
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?"
    r"|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?)"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


class UnsafeXMLError(ValueError):
    """Raised when a document declares a DOCTYPE (and so possibly entities)."""


def _check_identifier(value: object, field: str) -> None:
    """Require a non-blank string."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise ValueError(f"{field} must not be blank")


def _check_count(value: object, field: str) -> None:
    """Require a non-negative integer that is not a bool."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field} must be an int")
    if value < 0:
        raise ValueError(f"{field} must not be negative")


def _check_duration(value: object, field: str) -> None:
    """Require ``None`` or a finite, in-range, non-negative Decimal."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError(f"{field} must be a Decimal or None")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError(f"{field} is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``unstable`` records a failed attempt that was retried successfully.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is blank, unknown or out of range.
    """

    test_id: str
    status: str
    unstable: bool = False
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identifier(self.test_id, "test_id")
        _check_identifier(self.status, "status")
        if self.status not in _STATUSES:
            raise ValueError("unknown status")
        if not isinstance(self.unstable, bool):
            raise TypeError("unstable must be a bool")
        _check_duration(self.duration, "duration")


@dataclass(frozen=True)
class TestRecord:
    """Aggregated history of one test; counts are numbers of runs.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is out of range or contradicts another.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_identifier(self.test_id, "test_id")
        _check_identifier(self.classification, "classification")
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        for field in ("passed", "failed", "skipped"):
            _check_count(getattr(self, field), field)
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        _check_duration(self.duration_p95, "duration_p95")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness is out of range")
        if self.passed + self.failed == 0:
            raise ValueError("a record needs at least one executed run")
        if (
            (self.classification == STABLE_PASS and self.failed)
            or (self.classification == STABLE_FAIL and self.passed)
            or (
                self.classification == NEWLY_REGRESSED
                and not (self.passed and self.failed)
            )
            or (self.classification == FLAKY) != (self.flakiness > 0)
        ):
            raise ValueError("classification contradicts the counts")

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.passed + self.failed)


def _rank_key(record: TestRecord) -> tuple[Fraction, int, str]:
    """Most flaky first, then most failures, then identifier."""
    return (-record.flakiness, -record.failed, record.test_id)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked records plus the identifiers of tests that only ever skipped.

    Both tuples may be empty, because CI runs may contain only empty suites.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is out of range, identifiers are blank or
            repeated, counts exceed ``run_count``, or ordering is wrong.
    """

    run_count: int
    tests: tuple[TestRecord, ...]
    never_executed: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_count(self.run_count, "run_count")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError("run_count is out of range")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(record, TestRecord) for record in self.tests
        ):
            raise TypeError("tests must be a tuple of TestRecord")
        if not isinstance(self.never_executed, tuple):
            raise TypeError("never_executed must be a tuple")
        for test_id in self.never_executed:
            _check_identifier(test_id, "never_executed item")
        ids = [record.test_id for record in self.tests] + list(self.never_executed)
        if len(ids) != len(set(ids)):
            raise ValueError("test identifiers must be unique")
        if any(r.passed + r.failed + r.skipped > self.run_count for r in self.tests):
            raise ValueError("a record has more runs than run_count")
        if list(self.tests) != sorted(self.tests, key=_rank_key):
            raise ValueError("tests are not in ranked order")
        if list(self.never_executed) != sorted(self.never_executed):
            raise ValueError("never_executed is not sorted")


class _SafeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts as soon as a DOCTYPE starts."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("JUnit XML with a DOCTYPE declaration is not supported")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(text: str | None) -> Decimal | None:
    """Parse a ``time`` attribute; ``None`` means the attribute is absent."""
    if text is None:
        return None
    text = text.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise ValueError("invalid testcase time")
    value = Decimal(text.replace(",", ""))
    if value > MAX_DURATION_SECONDS:
        raise ValueError("testcase time is out of range")
    return value


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (element.get("name") or "").strip()
    if not name:
        raise ValueError("testcase without a name")
    classname = (element.get("classname") or "").strip()
    tags = {_local_name(child.tag) for child in element}
    marks = {(element.get(key) or "").lower() for key in ("status", "result")}
    if tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in tags or marks & _NOT_RUN:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        test_id=f"{classname}::{name}" if classname else name,
        status=status,
        unstable=status != SKIPPED and bool(tags & _FLAKY_TAGS),
        duration=_parse_time(element.get("time")),
    )


def parse_junit_xml(xml_data: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case results in document order.

    ``bytes`` are decoded according to the XML encoding rules.  A document with
    empty suites yields an empty tuple, but empty input is an error.

    Raises:
        TypeError: if ``xml_data`` is not ``str`` or ``bytes``.
        UnsafeXMLError: if the document declares a DOCTYPE.
        ValueError: if the input is empty, too long, not well-formed, not a
            JUnit report, or has a nameless or misplaced testcase or an invalid
            time.  Messages never include document content.
    """
    if not isinstance(xml_data, (str, bytes)):
        raise TypeError("xml_data must be str or bytes")
    if len(xml_data) > MAX_XML_LENGTH:
        raise ValueError("JUnit XML is too long")
    if isinstance(xml_data, str):
        xml_data = xml_data.removeprefix("\ufeff")
    if not xml_data.strip():
        raise ValueError("JUnit XML is empty")
    parser = ET.XMLParser(target=_SafeTreeBuilder())
    try:
        parser.feed(xml_data)
        root = parser.close()
    except UnsafeXMLError:
        raise
    except (ET.ParseError, LookupError, ValueError):
        raise ValueError("malformed JUnit XML") from None

    if _local_name(root.tag) not in _SUITE_TAGS:
        raise ValueError("root element must be testsuites or testsuite")

    cases: list[ET.Element] = []
    stack = [root]
    while stack:  # iterative, in document order, safe for deep nesting
        element = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(element)
            continue
        for child in reversed(element):
            child_tag = _local_name(child.tag)
            if child_tag in _SUITE_TAGS or (
                child_tag == "testcase" and tag == "testsuite"
            ):
                stack.append(child)
    if len(cases) != sum(_local_name(e.tag) == "testcase" for e in root.iter()):
        raise ValueError("testcase outside a testsuite")
    return tuple(_case_result(element) for element in cases)


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, tuple[str, bool]]:
    """Reduce one run to ``{test_id: (status, unstable)}``."""
    attempts: dict[str, list[CaseResult]] = {}
    for case in cases:
        attempts.setdefault(case.test_id, []).append(case)
    merged: dict[str, tuple[str, bool]] = {}
    for test_id, group in attempts.items():
        statuses = {case.status for case in group}
        status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
        unstable = any(case.unstable for case in group) or {PASSED, FAILED} <= statuses
        merged[test_id] = (status, unstable)
    return merged


def _build_record(
    test_id: str, history: list[tuple[str, bool]], durations: list[Decimal]
) -> TestRecord:
    """Classify one test that executed at least once."""
    executed = [status for status, _ in history if status != SKIPPED]
    unstable = sum(flag for _, flag in history)
    transitions = sum(a != b for a, b in zip(executed, executed[1:]))
    if not unstable and not transitions:
        classification = STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    elif not unstable and transitions == 1 and executed[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    score = Fraction(0)
    if classification == FLAKY:
        score = Fraction(transitions + unstable, 2 * len(executed) - 1)
    ordered = sorted(durations)
    p95 = ordered[(95 * len(ordered) + 99) // 100 - 1] if ordered else None
    return TestRecord(
        test_id=test_id,
        classification=classification,
        passed=executed.count(PASSED),
        failed=executed.count(FAILED),
        skipped=len(history) - len(executed),
        flakiness=score,
        duration_p95=p95,
    )


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first), one JUnit document each.

    A run may hold only empty suites, but ``runs`` itself must not be empty.
    A test absent from a run contributes nothing for that run.

    Raises:
        TypeError: if ``runs`` is not a list or tuple, or an item is not
            ``str`` or ``bytes``.
        UnsafeXMLError: if a document declares a DOCTYPE.
        ValueError: if there are no runs or too many, or a document is invalid
            (see :func:`parse_junit_xml`).  No partial report is produced.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must hold between 1 and {MAX_RUNS} documents")

    histories: dict[str, list[tuple[str, bool]]] = {}
    durations: dict[str, list[Decimal]] = {}
    for document in runs:
        cases = parse_junit_xml(document)
        for test_id, outcome in _merge_run(cases).items():
            histories.setdefault(test_id, []).append(outcome)
        for case in cases:
            if case.status != SKIPPED and case.duration is not None:
                durations.setdefault(case.test_id, []).append(case.duration)

    records: list[TestRecord] = []
    never_executed: list[str] = []
    for test_id, history in histories.items():
        if all(status == SKIPPED for status, _ in history):
            never_executed.append(test_id)
        else:
            records.append(
                _build_record(test_id, history, durations.get(test_id, []))
            )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(records, key=_rank_key)),
        never_executed=tuple(sorted(never_executed)),
    )


def _ratio(value: Fraction) -> str:
    """Render an exact fraction, always with a denominator."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal) -> str:
    """Render a duration exactly, without exponent or trailing zeros."""
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys and a trailing newline.

    ``tests`` keeps the ranked order.  Ratios and durations are strings so no
    precision is lost; an unknown duration is ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "test_id": record.test_id,
                "classification": record.classification,
                "flakiness": _ratio(record.flakiness),
                "pass_rate": _ratio(record.pass_rate),
                "passed": record.passed,
                "failed": record.failed,
                "skipped": record.skipped,
                "duration_p95_seconds": (
                    None
                    if record.duration_p95 is None
                    else _seconds(record.duration_p95)
                ),
            }
            for rank, record in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape(text: str) -> str:
    """Make a test identifier safe inside a Markdown table or list."""
    text = re.sub(r"\s", " ", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)


def render_markdown(report: FlakinessReport) -> str:
    """Render a report as a ranked Markdown triage table.

    A report without executed tests yields the table header only.  Tests that
    never executed are listed after the table.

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
    for rank, record in enumerate(report.tests, start=1):
        p95 = "-" if record.duration_p95 is None else _seconds(record.duration_p95)
        lines.append(
            f"| {rank} | {_escape(record.test_id)} | {record.classification} "
            f"| {_ratio(record.flakiness)} | {record.failed} | {record.passed} "
            f"| {record.skipped} | {_ratio(record.pass_rate)} | {p95} |"
        )
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_escape(test_id)}" for test_id in report.never_executed]
    return "\n".join(lines) + "\n"

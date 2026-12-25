"""Multi-run JUnit XML parsing and deterministic flaky-test triage.

Each JUnit XML document is one CI run; runs are given oldest first.  Tests are
identified by ``classname.name`` (or ``name`` without a class), stripped of
surrounding whitespace.

Parsing accepts ``<testsuites>`` or ``<testsuite>`` roots, nested suites, XML
namespaces, ``<failure>``/``<error>``/``<skipped>`` children, the Surefire
``<flakyFailure>``/``<flakyError>`` (passed on retry) and
``<rerunFailure>``/``<rerunError>`` elements, and the GoogleTest
``status="notrun"`` and ``result="skipped"|"suppressed"`` attributes.

Repeated entries for one test within a run are merged: any failure fails the
run, a failure next to a pass also marks it flaky, and the durations of the
executed entries are added.

Classification looks at executed (non-skipped) runs only:

- ``flaky``: an attempt both failed and passed within a run, or outcomes
  changed between runs in any way other than a single pass-to-fail step
  (including a single fail-to-pass recovery);
- ``newly_regressed``: one or more passes followed only by failures;
- ``stable_pass`` / ``stable_fail``: every executed run passed / failed.

Tests that were skipped in every run that reports them are not classified; they
are listed separately.  A run that does not mention a test is ignored for it.

The flakiness score of a flaky test is the fraction of adjacent attempts whose
outcome changes (a mixed run counts as two attempts); other classes score 0.
The p95 duration uses the nearest-rank method over executed runs that report a
time.

Deliberate limits: documents must be ``str`` (decode files first); any DOCTYPE
or ENTITY declaration is rejected; ``time`` must be a plain or exponent decimal
(``,`` thousands separators allowed) from 0 to :data:`MAX_DURATION_SECONDS`
with at most :data:`MAX_DURATION_DECIMALS` decimal places; suite-level
counters, errors and captured output are ignored.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_DURATION_DECIMALS = 30

_OUTCOMES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError"})

# Comments, CDATA and processing instructions are consumed (even unterminated,
# which keeps the scan linear) so that only real declarations are captured.
_DECLARATION_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)"
    r"|(<!DOCTYPE|<!ENTITY)",
    re.DOTALL,
)
_TIME_RE = re.compile(
    r"\+?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,4})?"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|&#~])")


def _check_test_id(test_id: object) -> None:
    """Require a non-blank, UTF-8 encodable string."""
    if not isinstance(test_id, str):
        raise TypeError("test_id must be a str")
    if not test_id.strip():
        raise ValueError("test_id must not be blank")
    try:
        test_id.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("test_id must be valid Unicode") from None


def _check_duration(duration: object, limit: Decimal | None) -> None:
    """Require ``None`` or a finite, non-negative, bounded ``Decimal``."""
    if duration is None:
        return
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not duration.is_finite() or duration < 0:
        raise ValueError("duration must be finite and non-negative")
    if limit is not None and duration > limit:
        raise ValueError("duration is too large")
    exponent = duration.as_tuple().exponent
    if not -MAX_DURATION_DECIMALS <= int(exponent) <= MAX_DURATION_DECIMALS:
        raise ValueError("duration has an unsupported exponent")


def _check_count(name: str, value: object) -> None:
    """Require a non-negative ``int`` that is not a ``bool``."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry.

    ``retried`` marks a pass that followed failed attempts in the same run.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field has an invalid value.
    """

    test_id: str
    outcome: str
    duration: Decimal | None = None
    retried: bool = False

    def __post_init__(self) -> None:
        _check_test_id(self.test_id)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _OUTCOMES:
            raise ValueError("outcome must be passed, failed or skipped")
        _check_duration(self.duration, MAX_DURATION_SECONDS)
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")
        if self.retried and self.outcome != PASSED:
            raise ValueError("only a passed case can be retried")


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history of one test that executed at least once.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field has an invalid or inconsistent value.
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
        _check_test_id(self.test_id)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        for name in ("passed", "failed", "skipped"):
            _check_count(name, getattr(self, name))
        if not self.passed + self.failed:
            raise ValueError("a triaged test must have executed")
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness must be between 0 and 1")
        if self.flakiness and self.classification != FLAKY:
            raise ValueError("only flaky tests may have a non-zero score")
        _check_duration(self.duration_p95, None)

    @property
    def pass_rate(self) -> Fraction:
        """Passed runs divided by executed runs."""
        return Fraction(self.passed, self.passed + self.failed)


def _rank_key(test: TestTriage) -> tuple[Fraction, int, str]:
    """Most flaky first, then most failures, then identifier."""
    return (-test.flakiness, -test.failed, test.test_id)


@dataclass(frozen=True)
class TriageReport:
    """Ranked triage of all runs.

    ``tests`` must be in rank order and ``skipped_only`` sorted; both may be
    empty when the runs contain no test cases.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is out of range, unordered or has duplicates.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_count("run_count", self.run_count)
        if not self.run_count:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestTriage) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestTriage")
        if not isinstance(self.skipped_only, tuple):
            raise TypeError("skipped_only must be a tuple")
        for test_id in self.skipped_only:
            _check_test_id(test_id)
        ids = [test.test_id for test in self.tests] + list(self.skipped_only)
        if len(ids) != len(set(ids)):
            raise ValueError("test identifiers must be unique")
        if list(self.tests) != sorted(self.tests, key=_rank_key):
            raise ValueError("tests must be in rank order")
        if list(self.skipped_only) != sorted(self.skipped_only):
            raise ValueError("skipped_only must be sorted")
        if any(t.passed + t.failed + t.skipped > self.run_count for t in self.tests):
            raise ValueError("a test has more results than there are runs")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str | None) -> Decimal | None:
    """Convert a ``time`` attribute; absent or blank means unknown."""
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if not _TIME_RE.fullmatch(text):
        raise ValueError("invalid testcase time")
    value = Decimal(text.replace(",", ""))
    if not value:
        return Decimal(0)
    _check_duration(value, MAX_DURATION_SECONDS)
    return value


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (element.get("name") or "").strip()
    if not name:
        raise ValueError("testcase without a name")
    classname = (element.get("classname") or "").strip()
    tags = {_local_name(child.tag) for child in element}

    retried = False
    if tags & _FAILURE_TAGS:
        outcome = FAILED
    elif (
        "skipped" in tags
        or element.get("status") == "notrun"
        or element.get("result") in ("skipped", "suppressed")
    ):
        outcome = SKIPPED
    else:
        outcome = PASSED
        retried = bool(tags & _RETRY_TAGS)
    return CaseResult(
        test_id=f"{classname}.{name}" if classname else name,
        outcome=outcome,
        duration=_parse_time(element.get("time")),
        retried=retried,
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    A suite without test cases (such as ``<testsuite/>``) yields an empty
    tuple; an empty or blank document is an error.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is blank, declares a DOCTYPE or ENTITY, is
            malformed, is not a JUnit report, or has an unnamed or misplaced
            test case or an invalid ``time``.  Messages never quote content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip("\ufeff")
    if not text.strip():
        raise ValueError("JUnit XML document is empty")
    if any(match.group(1) for match in _DECLARATION_RE.finditer(text)):
        raise ValueError("DOCTYPE and ENTITY declarations are not supported")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeError):
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in _SUITE_TAGS:
        raise ValueError("root element must be testsuites or testsuite")

    cases: list[ET.Element] = []
    stack = [root]
    while stack:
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
    total = sum(_local_name(element.tag) == "testcase" for element in root.iter())
    if total != len(cases):
        raise ValueError("testcase found outside a testsuite")
    return tuple(_case_result(element) for element in cases)


def _merge(entries: list[CaseResult]) -> tuple[tuple[str, ...], Decimal | None]:
    """Reduce one run's entries to its attempts (final last) and duration."""
    executed = [entry for entry in entries if entry.outcome != SKIPPED]
    if not executed:
        return (), None
    failed = any(entry.outcome == FAILED for entry in executed)
    passed = any(entry.outcome == PASSED for entry in executed)
    if failed and passed:
        attempts: tuple[str, ...] = (PASSED, FAILED)
    elif failed:
        attempts = (FAILED,)
    elif any(entry.retried for entry in executed):
        attempts = (FAILED, PASSED)
    else:
        attempts = (PASSED,)
    times = [entry.duration for entry in executed if entry.duration is not None]
    with localcontext() as context:
        context.prec = 100
        duration = sum(times, Decimal(0)) if times else None
    return attempts, duration


def _triage(
    test_id: str, history: list[tuple[tuple[str, ...], Decimal | None]]
) -> TestTriage:
    """Classify one test from its per-run results, oldest first."""
    executed = [attempts for attempts, _ in history if attempts]
    finals = [attempts[-1] for attempts in executed]
    sequence = [outcome for attempts in executed for outcome in attempts]
    changes = sum(a != b for a, b in zip(sequence, sequence[1:]))
    mixed = any(len(attempts) > 1 for attempts in executed)

    score = Fraction(0)
    if not mixed and not changes:
        classification = STABLE_PASS if finals[0] == PASSED else STABLE_FAIL
    elif not mixed and changes == 1 and finals[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
        score = Fraction(changes, len(sequence) - 1)

    times = sorted(duration for _, duration in history if duration is not None)
    rank = (95 * len(times) + 99) // 100  # ceil(0.95 * n)
    return TestTriage(
        test_id=test_id,
        classification=classification,
        passed=finals.count(PASSED),
        failed=finals.count(FAILED),
        skipped=len(history) - len(executed),
        flakiness=score,
        duration_p95=times[rank - 1] if times else None,
    )


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> TriageReport:
    """Aggregate parsed runs, oldest first, into a ranked report.

    ``runs`` must be a non-empty list or tuple.  An individual run may be empty
    (an empty suite).

    Raises:
        TypeError: if ``runs``, a run or a case has the wrong type.
        ValueError: if ``runs`` is empty.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not runs:
        raise ValueError("at least one run is required")

    histories: dict[str, list[tuple[tuple[str, ...], Decimal | None]]] = {}
    for run in runs:
        if not isinstance(run, (list, tuple)):
            raise TypeError("each run must be a list or tuple")
        grouped: dict[str, list[CaseResult]] = {}
        for case in run:
            if not isinstance(case, CaseResult):
                raise TypeError("each case must be a CaseResult")
            grouped.setdefault(case.test_id, []).append(case)
        for test_id, entries in grouped.items():
            histories.setdefault(test_id, []).append(_merge(entries))

    tests: list[TestTriage] = []
    skipped_only: list[str] = []
    for test_id, history in histories.items():
        if any(attempts for attempts, _ in history):
            tests.append(_triage(test_id, history))
        else:
            skipped_only.append(test_id)
    return TriageReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def analyze_junit_runs(documents: Sequence[str]) -> TriageReport:
    """Parse JUnit XML documents, oldest run first, and triage them.

    Raises:
        TypeError: if ``documents`` is not a list or tuple of strings.
        ValueError: if ``documents`` is empty or a document is rejected by
            :func:`parse_junit_run`.
    """
    if not isinstance(documents, (list, tuple)):
        raise TypeError("documents must be a list or tuple")
    return aggregate_runs([parse_junit_run(document) for document in documents])


def _ratio(value: Fraction) -> str:
    """Render an exact fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Render a duration exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def report_to_json(report: TriageReport) -> str:
    """Render a report as deterministic JSON ending in a newline.

    Ratios and durations are strings so that they stay exact.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    summary = {
        name: sum(test.classification == name for test in report.tests)
        for name in _CLASSIFICATIONS
    }
    summary["skipped_only"] = len(report.skipped_only)
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": test.test_id,
                "classification": test.classification,
                "flakiness": _ratio(test.flakiness),
                "pass_rate": _ratio(test.pass_rate),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "duration_p95": _seconds(test.duration_p95),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make text safe for a single Markdown table cell or list item."""
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", re.sub(r"\s", " ", text))


def report_to_markdown(report: TriageReport) -> str:
    """Render a report as a deterministic Markdown triage table.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = ["# Flaky test triage", "", f"Runs analysed: {report.run_count}", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Flakiness | Failures | Passes "
            "| Skips | Pass rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            p95 = _seconds(test.duration_p95)
            lines.append(
                f"| {rank} | {_cell(test.test_id)} | {_cell(test.classification)} "
                f"| {_ratio(test.flakiness)} | {test.failed} | {test.passed} "
                f"| {test.skipped} | {_ratio(test.pass_rate)} "
                f"| {'n/a' if p95 is None else p95} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_cell(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"

"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`parse_junit_run` turns the JUnit XML of one CI run into a
:class:`RunResult`, :func:`classify_runs` aggregates runs given oldest first,
and :func:`render_json` / :func:`render_markdown` emit the triage tables.

Parsing
    The root must be ``<testsuites>`` or ``<testsuite>``; suites may nest or be
    empty and XML namespaces are ignored.  A case is failed with a
    ``<failure>``/``<error>`` child, otherwise skipped with a ``<skipped>``
    child or ``status="notrun"``/``"disabled"``, otherwise flaky with a Surefire
    ``<flakyFailure>``, ``<flakyError>``, ``<rerunFailure>`` or
    ``<rerunError>`` child, otherwise passed.  A test is identified by
    ``(classname, name)``.  When it repeats within a run the last executed
    attempt is final, and a final pass after a failure is flaky.  Documents with
    a DOCTYPE (the only place an ENTITY can be declared) are rejected before
    parsing.  Report free text is never retained or echoed in errors.

Classification
    Only runs where a test executed (passed, failed or flaky) count; skipped
    and absent runs are ignored.

    - ``flaky``: any run was flaky, or results are mixed other than below
      (including a failure that was later fixed);
    - ``stable_pass`` / ``stable_fail``: every executed run passed / failed;
    - ``newly_regressed``: one or more passes followed only by failures.

    Tests that never executed get no class and are listed separately.  The pass
    rate is the exact fraction of executed runs that ended passing (flaky runs
    ended passing).  The failure count is the number of runs that ended failed.
    Flakiness is zero unless the class is ``flaky``; then it is the fraction of
    adjacent outcomes that differ, a flaky run counting as fail then pass.  p95
    is the nearest-rank percentile of the durations of all executed attempts.

Deliberate limits
    Input is decoded text (``str``), one XML document per run; an encoding named
    in the XML declaration is ignored.  Sizes are bounded by :data:`MAX_RUNS`,
    :data:`MAX_XML_CHARS`, :data:`MAX_TEST_CASES` (per run),
    :data:`MAX_NAME_CHARS`, :data:`MAX_RUN_ID_CHARS`, :data:`MAX_TIME_CHARS`
    and :data:`MAX_DURATION_SECONDS`.  ``time`` is a non-negative decimal number
    of seconds, optionally with an exponent or comma thousands separators.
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
FLAKY_RUN = "flaky"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_RUNS = 1_000
MAX_XML_CHARS = 10_000_000
MAX_TEST_CASES = 100_000
MAX_NAME_CHARS = 4_096
MAX_RUN_ID_CHARS = 200
MAX_TIME_CHARS = 64
MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_ATTEMPT_STATUSES = (PASSED, FAILED, SKIPPED, FLAKY_RUN)
_HISTORY_STATUSES = (*_ATTEMPT_STATUSES, ABSENT)
_EXECUTED = frozenset({PASSED, FAILED, FLAKY_RUN})
_FAILURE_TAGS = frozenset({"failure", "error"})
_RERUN_TAGS = frozenset({"flakyFailure", "flakyError", "rerunFailure", "rerunError"})
_NOT_RUN = frozenset({"notrun", "disabled"})
_TIME_RE = re.compile(
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", re.ASCII
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|#~!&])")


class JUnitError(ValueError):
    """Malformed, empty or out-of-range input."""


class UnsafeXMLError(JUnitError):
    """The XML carries a DOCTYPE, ENTITY or other markup declaration."""


def _check_text(value: object, label: str, limit: int) -> None:
    """Require an encodable ``str`` of at most ``limit`` characters."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str")
    if len(value) > limit:
        raise JUnitError(f"{label} is longer than {limit} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise JUnitError(f"{label} is not valid Unicode") from None


def _check_run_id(run_id: object) -> None:
    """Require a non-empty, printable run id without surrounding whitespace."""
    _check_text(run_id, "run_id", MAX_RUN_ID_CHARS)
    assert isinstance(run_id, str)
    if not run_id or run_id != run_id.strip() or not run_id.isprintable():
        raise JUnitError("run_id must be non-empty, printable and untrimmed")


def _check_identity(classname: object, name: object) -> None:
    """Validate a test's ``classname`` (may be empty) and ``name``."""
    _check_text(classname, "classname", MAX_NAME_CHARS)
    _check_text(name, "name", MAX_NAME_CHARS)
    assert isinstance(name, str)
    if not name.strip():
        raise JUnitError("test case name must not be empty")


def _check_duration(value: object) -> None:
    """Require a finite ``Decimal`` within the duration range."""
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise JUnitError("duration is out of range")


def _check_tuple(value: object, label: str) -> None:
    """Require a tuple."""
    if not isinstance(value, tuple):
        raise TypeError(f"{label} must be a tuple")


@dataclass(frozen=True)
class CaseAttempt:
    """One ``<testcase>`` element; ``duration`` is in seconds, if reported."""

    classname: str
    name: str
    status: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.status, str):
            raise TypeError("status must be a str")
        if self.status not in _ATTEMPT_STATUSES:
            raise JUnitError("unknown status")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class RunResult:
    """The attempts of one CI run in report order; may be empty."""

    run_id: str
    attempts: tuple[CaseAttempt, ...]

    def __post_init__(self) -> None:
        _check_run_id(self.run_id)
        _check_tuple(self.attempts, "attempts")
        if not all(isinstance(item, CaseAttempt) for item in self.attempts):
            raise TypeError("attempts must contain CaseAttempt items")
        if len(self.attempts) > MAX_TEST_CASES:
            raise JUnitError(f"a run may hold at most {MAX_TEST_CASES} test cases")


@dataclass(frozen=True)
class TestRecord:
    """One test across all runs.

    ``history`` has one status per run, oldest first.  ``durations`` holds the
    reported durations of executed attempts.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    history: tuple[str, ...]
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        _check_tuple(self.history, "history")
        _check_tuple(self.durations, "durations")
        if not all(isinstance(status, str) for status in self.history):
            raise TypeError("history must contain str items")
        if any(status not in _HISTORY_STATUSES for status in self.history):
            raise JUnitError("unknown status in history")
        if all(status == ABSENT for status in self.history):
            raise JUnitError("history must include the test in at least one run")
        for duration in self.durations:
            _check_duration(duration)
        if self.durations and not self.executed:
            raise JUnitError("a test that never executed cannot have durations")

    @property
    def executed(self) -> int:
        """Number of runs in which the test executed."""
        return sum(status in _EXECUTED for status in self.history)

    @property
    def failure_count(self) -> int:
        """Number of runs that ended failed."""
        return self.history.count(FAILED)

    @property
    def classification(self) -> str | None:
        """The triage class, or ``None`` if the test never executed."""
        seen = [status for status in self.history if status in _EXECUTED]
        if not seen:
            return None
        if FLAKY_RUN not in seen:
            if FAILED not in seen:
                return STABLE_PASS
            if PASSED not in seen:
                return STABLE_FAIL
            if PASSED not in seen[seen.index(FAILED) :]:
                return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact pass fraction, or ``None`` if the test never executed."""
        if not self.executed:
            return None
        return Fraction(self.executed - self.failure_count, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Fraction of adjacent outcomes that differ, for flaky tests only."""
        if self.classification != FLAKY:
            return Fraction(0)
        outcomes: list[str] = []
        for status in self.history:
            if status == FLAKY_RUN:
                outcomes += (FAILED, PASSED)
            elif status in _EXECUTED:
                outcomes.append(status)
        flips = sum(a != b for a, b in zip(outcomes, outcomes[1:]))
        return Fraction(flips, len(outcomes) - 1)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration, or ``None`` without samples."""
        if not self.durations:
            return None
        rank = (95 * len(self.durations) + 99) // 100
        return sorted(self.durations)[rank - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated records for the ordered ``run_ids``."""

    run_ids: tuple[str, ...]
    tests: tuple[TestRecord, ...]

    def __post_init__(self) -> None:
        _check_tuple(self.run_ids, "run_ids")
        _check_tuple(self.tests, "tests")
        for run_id in self.run_ids:
            _check_run_id(run_id)
        _check_run_count(self.run_ids)
        if len(set(self.run_ids)) != len(self.run_ids):
            raise JUnitError("run ids must be unique")
        if not all(isinstance(test, TestRecord) for test in self.tests):
            raise TypeError("tests must contain TestRecord items")
        if any(len(test.history) != len(self.run_ids) for test in self.tests):
            raise JUnitError("every history must have one status per run")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise JUnitError("tests must be unique")

    @property
    def ranked(self) -> tuple[TestRecord, ...]:
        """Executed tests by flakiness, then failure count, then identity."""
        return tuple(
            sorted(
                (test for test in self.tests if test.executed),
                key=lambda t: (-t.flakiness, -t.failure_count, t.classname, t.name),
            )
        )

    @property
    def never_executed(self) -> tuple[TestRecord, ...]:
        """Tests that were only ever skipped, sorted by identity."""
        return tuple(
            sorted(
                (test for test in self.tests if not test.executed),
                key=lambda t: (t.classname, t.name),
            )
        )


def _check_run_count(runs: Sequence[object]) -> None:
    """Require between one and :data:`MAX_RUNS` runs."""
    if not 1 <= len(runs) <= MAX_RUNS:
        raise JUnitError(f"between 1 and {MAX_RUNS} runs are required")


def _reject_declarations(text: str) -> None:
    """Raise if the XML prolog holds any ``<!`` construct other than a comment."""
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<?", position):
            opening, closing = "<?", "?>"
        elif text.startswith("<!--", position):
            opening, closing = "<!--", "-->"
        elif text.startswith("<!", position):
            raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not supported")
        else:
            return
        end = text.find(closing, position + len(opening))
        if end < 0:
            return  # unterminated: the XML parser reports it
        position = end + len(closing)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str | None) -> Decimal | None:
    """Convert a ``time`` attribute to exact seconds."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(value):
        raise JUnitError("invalid test case time")
    return Decimal(value.replace(",", ""))


def _attempt(element: ET.Element) -> CaseAttempt:
    """Convert one ``<testcase>`` element."""
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in tags or element.get("status") in _NOT_RUN:
        status = SKIPPED
    elif tags & _RERUN_TAGS:
        status = FLAKY_RUN
    else:
        status = PASSED
    return CaseAttempt(
        classname=element.get("classname", ""),
        name=element.get("name", ""),
        status=status,
        duration=_parse_time(element.get("time")),
    )


def parse_junit_run(run_id: str, xml_text: str) -> RunResult:
    """Parse the JUnit XML report of one CI run.

    Suites without test cases are valid and give a run with no attempts; an
    empty or blank ``xml_text`` is not.

    Raises:
        TypeError: if either argument is not a string.
        UnsafeXMLError: if the document declares a DOCTYPE or ENTITY.
        JUnitError: if ``run_id`` is invalid, or the XML is blank, too large,
            malformed, not JUnit, or has an invalid test name or time.
    """
    _check_run_id(run_id)
    _check_text(xml_text, "xml_text", MAX_XML_CHARS)
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise JUnitError("xml_text is empty")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitError(f"malformed XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitError("root element must be testsuites or testsuite")
    return RunResult(
        run_id,
        tuple(
            _attempt(element)
            for element in root.iter()
            if _local_name(element.tag) == "testcase"
        ),
    )


def _merge(statuses: list[str]) -> str:
    """Combine the attempts of one test within one run."""
    executed = [status for status in statuses if status != SKIPPED]
    if not executed:
        return SKIPPED
    if executed[-1] == FAILED:
        return FAILED
    if FAILED in executed or FLAKY_RUN in executed:
        return FLAKY_RUN
    return PASSED


def classify_runs(runs: Sequence[RunResult]) -> FlakinessReport:
    """Aggregate runs, ordered oldest first, into a :class:`FlakinessReport`.

    Runs may contain no attempts, but at least one run is required.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of :class:`RunResult`.
        JUnitError: if there are no runs, too many, or duplicate run ids.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not all(isinstance(run, RunResult) for run in runs):
        raise TypeError("runs must contain RunResult items")
    _check_run_count(runs)
    if len({run.run_id for run in runs}) != len(runs):
        raise JUnitError("run ids must be unique")

    histories: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, run in enumerate(runs):
        grouped: dict[tuple[str, str], list[str]] = {}
        for attempt in run.attempts:
            key = (attempt.classname, attempt.name)
            grouped.setdefault(key, []).append(attempt.status)
            samples = durations.setdefault(key, [])
            if attempt.status != SKIPPED and attempt.duration is not None:
                samples.append(attempt.duration)
        for key, statuses in grouped.items():
            history = histories.setdefault(key, [ABSENT] * len(runs))
            history[index] = _merge(statuses)

    return FlakinessReport(
        tuple(run.run_id for run in runs),
        tuple(
            TestRecord(*key, tuple(histories[key]), tuple(durations[key]))
            for key in sorted(histories)
        ),
    )


def _ratio(value: Fraction) -> str:
    """Format an exact fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value.copy_abs(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _row(test: TestRecord) -> dict[str, object]:
    """Build the JSON object for one test."""
    rate = test.pass_rate
    return {
        "classname": test.classname,
        "name": test.name,
        "classification": test.classification,
        "flakiness": _ratio(test.flakiness),
        "pass_rate": None if rate is None else _ratio(rate),
        "failure_count": test.failure_count,
        "executed_runs": test.executed,
        "duration_p95_seconds": _seconds(test.duration_p95),
        "history": list(test.history),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the triage table as JSON with sorted keys and a final newline.

    ``tests`` is in rank order.  Fractions and durations are exact strings.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_ids": list(report.run_ids),
        "tests": [_row(test) for test in report.ranked],
        "never_executed": [_row(test) for test in report.never_executed],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape(text: str) -> str:
    """Make ``text`` safe inside a Markdown table cell."""
    visible = "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
        for c in text
    )
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", visible)


def _label(test: TestRecord) -> str:
    """Return the escaped ``classname::name`` of a test."""
    return _escape(f"{test.classname}::{test.name}" if test.classname else test.name)


def render_markdown(report: FlakinessReport) -> str:
    """Render the triage table as Markdown with a final newline.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "# Test flakiness triage",
        "",
        "Runs (oldest first): " + ", ".join(_escape(r) for r in report.run_ids),
        "",
    ]
    if report.ranked:
        lines += [
            "| Rank | Test | Class | Flakiness | Pass rate | Failures "
            "| Executed | p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, test in enumerate(report.ranked, start=1):
            rate = test.pass_rate
            assert rate is not None and test.classification is not None
            cells = (
                str(rank),
                _label(test),
                _escape(test.classification),
                _ratio(test.flakiness),
                _ratio(rate),
                str(test.failure_count),
                str(test.executed),
                _seconds(test.duration_p95) or "-",
                ", ".join(test.history),
            )
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_label(test)}" for test in report.never_executed]
    return "\n".join(lines) + "\n"

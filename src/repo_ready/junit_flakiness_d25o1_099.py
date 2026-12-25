"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`parse_junit_xml` reads one report, :func:`aggregate_runs` combines an
ordered (oldest first) list of CI runs, and :func:`to_json` and
:func:`to_markdown` render the triage tables.

Each test gets one state per run: ``passed``, ``failed``, ``flaky`` (it both
failed and passed within that run, through a Surefire ``flakyFailure`` /
``flakyError`` element or repeated ``<testcase>`` entries), ``skipped`` or
``absent``.  Skipped and absent runs are ignored by classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, including a test that failed and later recovered.

Tests never executed have no classification and are listed separately.  The
pass rate is the exact fraction of executed runs that passed cleanly.  The
duration p95 uses the nearest-rank method over every non-skipped entry that has
a ``time``.  Flakiness is zero unless a test is ``flaky``; then it is the number
of state changes between consecutive executed runs plus the number of runs that
were flaky in themselves.  The failure count is the number of ``failed`` and
``flaky`` runs.

Deliberate limits:

- Reports are ``str``; the caller decodes files (any encoding declaration is
  ignored).  One run is one document of at most :data:`MAX_DOCUMENT_CHARS`
  characters, and at most :data:`MAX_RUNS` runs are aggregated.
- The root must be ``<testsuites>`` or ``<testsuite>``; namespaces are ignored.
- Tests are identified by ``(classname, name)`` only, not by suite or file.
- ``time`` is a non-negative decimal number of seconds, optionally with an
  exponent or comma thousands separators, at most :data:`MAX_DURATION_SECONDS`.
- Any DOCTYPE or ENTITY declaration is rejected.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
FLAKY_RUN = "flaky"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DOCUMENT_CHARS = 10_000_000
MAX_RUNS = 1000
MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_TIME_CHARS = 64

_CASE_STATES = (PASSED, FAILED, FLAKY_RUN, SKIPPED)
_RUN_STATES = (*_CASE_STATES, ABSENT)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,3})?"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~#])")


class JUnitParseError(ValueError):
    """A report is empty, too large, unsafe, malformed or not JUnit XML."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry; ``duration`` is ``None`` without a ``time``.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a name, outcome or duration is invalid.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _CASE_STATES:
            raise ValueError("unknown outcome")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestTriage:
    """The history of one test: one state per run, plus its durations.

    ``durations`` may be empty when no entry reported a time.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a name, state or duration is invalid, or ``history``
            is empty or entirely ``absent``.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    history: tuple[str, ...]
    durations: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.history, tuple) or not all(
            isinstance(state, str) for state in self.history
        ):
            raise TypeError("history must be a tuple of str")
        if any(state not in _RUN_STATES for state in self.history):
            raise ValueError("history contains an unknown state")
        if all(state == ABSENT for state in self.history):
            raise ValueError("history must record the test in at least one run")
        if not isinstance(self.durations, tuple):
            raise TypeError("durations must be a tuple")
        for duration in self.durations:
            _check_duration(duration)

    @property
    def _executed(self) -> tuple[str, ...]:
        return tuple(s for s in self.history if s not in (SKIPPED, ABSENT))

    @property
    def executed_runs(self) -> int:
        """Number of runs in which the test ran."""
        return len(self._executed)

    @property
    def passed_runs(self) -> int:
        """Number of runs that passed cleanly."""
        return self.history.count(PASSED)

    @property
    def skipped_runs(self) -> int:
        """Number of runs in which the test was skipped."""
        return self.history.count(SKIPPED)

    @property
    def failure_count(self) -> int:
        """Number of runs with at least one failed attempt."""
        return self.history.count(FAILED) + self.history.count(FLAKY_RUN)

    @property
    def classification(self) -> str | None:
        """The classification, or ``None`` if the test never executed."""
        states = self._executed
        if not states:
            return None
        if all(state == PASSED for state in states):
            return STABLE_PASS
        if all(state == FAILED for state in states):
            return STABLE_FAIL
        first_other = next(i for i, s in enumerate(states) if s != PASSED)
        if first_other and all(s == FAILED for s in states[first_other:]):
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> int:
        """State changes plus in-run flakes for ``flaky`` tests, else zero."""
        if self.classification != FLAKY:
            return 0
        states = self._executed
        changes = sum(a != b for a, b in zip(states, states[1:]))
        return changes + states.count(FLAKY_RUN)

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed runs that passed, or ``None``."""
        if not self.executed_runs:
            return None
        return Fraction(self.passed_runs, self.executed_runs)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration, or ``None``."""
        if not self.durations:
            return None
        rank = math.ceil(Fraction(95 * len(self.durations), 100))
        return sorted(self.durations)[rank - 1]


@dataclass(frozen=True)
class TriageReport:
    """Aggregated tests over ``run_count`` runs.

    ``tests`` may be empty when every suite was empty.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is out of range, a history length differs
            from it, or a test appears twice.
    """

    run_count: int
    tests: tuple[TestTriage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError(f"run_count must be between 1 and {MAX_RUNS}")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestTriage) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestTriage")
        if any(len(test.history) != self.run_count for test in self.tests):
            raise ValueError("every history must have run_count entries")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("tests must be unique")

    @property
    def ranked(self) -> tuple[TestTriage, ...]:
        """Executed tests by flakiness, then failures (descending), then id."""
        return tuple(
            sorted(
                (t for t in self.tests if t.executed_runs),
                key=lambda t: (-t.flakiness, -t.failure_count, t.classname, t.name),
            )
        )

    @property
    def never_executed(self) -> tuple[TestTriage, ...]:
        """Tests that were only ever skipped, sorted by identifier."""
        return tuple(
            sorted(
                (t for t in self.tests if not t.executed_runs),
                key=lambda t: (t.classname, t.name),
            )
        )


def _check_identity(classname: object, name: object) -> None:
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name or name != name.strip() or classname != classname.strip():
        raise ValueError("name must be non-empty and names must be stripped")


def _check_duration(duration: object) -> None:
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal")
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


def _has_declaration(text: str) -> bool:
    """Whether the prolog holds a DOCTYPE or ENTITY declaration.

    These are only legal in the prolog; anywhere else the XML parser itself
    rejects them, while the same characters in CDATA or comments are harmless.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<?", position):
            opening, closing = "<?", "?>"
        elif text.startswith("<!--", position):
            opening, closing = "<!--", "-->"
        else:
            return text.startswith(("<!DOCTYPE", "<!ENTITY"), position)
        end = text.find(closing, position + len(opening))
        if end < 0:
            return False
        position = end + len(closing)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_time(value: str | None) -> Decimal | None:
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise JUnitParseError("testcase has a malformed time attribute")
    duration = Decimal(text.replace(",", ""))
    if duration > MAX_DURATION_SECONDS:
        raise JUnitParseError("testcase time is out of range")
    return duration


def _parse_case(element: ET.Element) -> CaseResult:
    name = element.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    status = element.get("status", "").strip().lower()
    if tags & {"failure", "error", "rerunFailure", "rerunError"}:
        outcome = FAILED
    elif tags & {"flakyFailure", "flakyError"}:
        outcome = FLAKY_RUN
    elif "skipped" in tags or status in ("notrun", "disabled", "skipped"):
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        classname=element.get("classname", "").strip(),
        name=name,
        outcome=outcome,
        duration=_parse_time(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    Empty suites are accepted and yield an empty tuple; an empty or blank
    document is not.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        JUnitParseError: if the document is empty, too large, declares a
            DOCTYPE or ENTITY, is malformed, is not JUnit XML, or has a test
            case with no name or a bad ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if len(xml_text) > MAX_DOCUMENT_CHARS:
        raise JUnitParseError("document is too large")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitParseError("document is empty")
    # expat would silently consume a second BOM and then honour a DOCTYPE that
    # the prolog scan below could not see past.
    if text.startswith(_BOM):
        raise JUnitParseError("document has more than one byte-order mark")
    if _has_declaration(text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitParseError("malformed XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    stack = [root]
    while stack:
        element = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_parse_case(element))
        elif tag in ("testsuites", "testsuite"):
            stack.extend(reversed(element))
    return tuple(cases)


def _run_state(outcomes: list[str]) -> str:
    """Combine every entry for one test within one run."""
    if FLAKY_RUN in outcomes or (PASSED in outcomes and FAILED in outcomes):
        return FLAKY_RUN
    for state in (FAILED, PASSED):
        if state in outcomes:
            return state
    return SKIPPED


def aggregate_runs(runs: Sequence[str]) -> TriageReport:
    """Aggregate JUnit reports, one per CI run, ordered oldest first.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of ``str``.
        ValueError: if ``runs`` is empty or longer than :data:`MAX_RUNS`.
        JUnitParseError: if any report is invalid (see
            :func:`parse_junit_xml`); the message gives its zero-based index.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple of str")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must hold between 1 and {MAX_RUNS} reports")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a str")

    histories: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, xml_text in enumerate(runs):
        try:
            cases = parse_junit_xml(xml_text)
        except JUnitParseError as exc:
            raise JUnitParseError(f"run {index}: {exc}") from None
        outcomes: dict[tuple[str, str], list[str]] = {}
        for case in cases:
            key = (case.classname, case.name)
            outcomes.setdefault(key, []).append(case.outcome)
            times = durations.setdefault(key, [])
            if case.duration is not None and case.outcome != SKIPPED:
                times.append(case.duration)
        for key, entries in outcomes.items():
            history = histories.setdefault(key, [ABSENT] * len(runs))
            history[index] = _run_state(entries)

    return TriageReport(
        run_count=len(runs),
        tests=tuple(
            TestTriage(*key, tuple(histories[key]), tuple(durations[key]))
            for key in sorted(histories)
        ),
    )


def _format_seconds(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value.copy_abs(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _format_rate(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _row(test: TestTriage) -> dict[str, object]:
    return {
        "classname": test.classname,
        "name": test.name,
        "classification": test.classification,
        "flakiness": test.flakiness,
        "failure_count": test.failure_count,
        "passed_runs": test.passed_runs,
        "executed_runs": test.executed_runs,
        "skipped_runs": test.skipped_runs,
        "pass_rate": _format_rate(test.pass_rate),
        "duration_p95_seconds": _format_seconds(test.duration_p95),
        "history": list(test.history),
    }


def to_json(report: TriageReport) -> str:
    """Render ``report`` as deterministic JSON ending in a newline.

    Pass rates are reduced ``"numerator/denominator"`` strings and durations
    are decimal strings, so no precision is lost.  A report with no tests is
    accepted.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    payload = {
        "run_count": report.run_count,
        "tests": [_row(test) for test in report.ranked],
        "never_executed": [_row(test) for test in report.never_executed],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape(test: TestTriage) -> str:
    """Return a test identifier that is safe inside a Markdown table cell."""
    label = f"{test.classname}::{test.name}" if test.classname else test.name
    label = "".join(c if c.isprintable() else " " for c in label)
    label = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", label)


def to_markdown(report: TriageReport) -> str:
    """Render ``report`` as a ranked Markdown triage table.

    A report with no tests is accepted.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = ["# Test triage", "", f"Runs: {report.run_count}", ""]
    if report.ranked:
        lines.append(
            "| Rank | Test | Classification | Flakiness | Failures "
            "| Pass rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.ranked, start=1):
            p95 = _format_seconds(test.duration_p95)
            lines.append(
                f"| {rank} | {_escape(test)} | {test.classification} "
                f"| {test.flakiness} | {test.failure_count} "
                f"| {_format_rate(test.pass_rate)} "
                f"| {'-' if p95 is None else p95} |"
            )
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines.extend(["", "## Never executed", ""])
        lines.extend(f"- {_escape(test)}" for test in report.never_executed)
    return "\n".join(lines) + "\n"

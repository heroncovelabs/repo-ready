"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Use :func:`aggregate_runs` on CI runs given oldest first, then render the
result with :func:`to_json` or :func:`to_markdown`.

Parsing
    The root must be ``<testsuites>`` or ``<testsuite>`` (namespaces ignored);
    suites may nest.  Documents with a ``<!DOCTYPE`` or ``<!ENTITY``
    declaration are rejected before parsing.  A test is identified by
    ``(classname, name)``; a missing classname falls back to the enclosing
    suite's name.  ``<failure>``/``<error>`` mean failed,
    ``<flakyFailure>``/``<flakyError>`` (Surefire reruns) mean flaky,
    ``<skipped>`` or a not-run ``status``/``result`` attribute mean skipped.
    Repeated cases for one test within a run are merged: flaky if it both
    passed and failed, else failed, else passed, else skipped.

Classification (skipped and absent runs are ignored)
    ``stable_pass``: every executed run passed.  ``stable_fail``: every one
    failed.  ``newly_regressed``: one or more passes followed only by one or
    more failures.  ``flaky``: anything else, including a recovery (fail then
    pass) and any run that was flaky in itself.  Tests never executed have no
    classification and are listed as ``skipped_only``.

Metrics
    ``pass_rate`` is cleanly passed runs over executed runs, as an exact
    fraction.  ``failure_count`` counts failed and flaky runs.  ``flakiness``
    is zero unless the class is flaky; otherwise it is
    ``(changes + flaky_runs) / (executed - 1 + flaky_runs)``, where changes
    are pass/fail switches between consecutive executed runs (a flaky run
    ends as a pass).  ``duration_p95`` is the nearest-rank 95th percentile of
    the recorded times of executed attempts, rounded half-even to
    microseconds.  Entries rank by flakiness, then failure count (both
    descending), then classname and name.

Deliberate limits
    Reports must be already-decoded ``str`` (no ``bytes``).  Times must be
    between 0 and :data:`MAX_DURATION_SECONDS` inclusive; comma thousands
    separators are accepted, comma decimal marks are not.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
FLAKY_RUN = "flaky"
SKIPPED = "skipped"
OUTCOMES = (PASSED, FAILED, FLAKY_RUN, SKIPPED)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_MICROSECOND = Decimal("0.000001")
_TIME_RE = re.compile(
    r"\s*\+?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*",
    re.ASCII,
)
_FAILED_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_NOT_RUN = frozenset({"notrun", "skipped", "disabled", "suppressed"})


class JUnitParseError(ValueError):
    """A report is empty, malformed or not a usable JUnit document."""


class UnsafeXMLError(JUnitParseError):
    """A report carries a DOCTYPE or ENTITY declaration."""


def _check_text(value: object, field: str, *, allow_empty: bool = False) -> None:
    """Require a string, non-blank unless ``allow_empty``."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must not be empty")


def _check_tuple(value: object, field: str) -> None:
    """Require a tuple."""
    if not isinstance(value, tuple):
        raise TypeError(f"{field} must be a tuple")


def _check_duration(value: object) -> None:
    """Require a finite Decimal within the supported duration range."""
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One test's merged result in a report or run.

    ``classname`` may be empty.  ``durations`` holds the times of executed
    attempts and may be empty.  Raises ``TypeError`` for wrong types and
    ``ValueError`` for a blank name, unknown outcome or bad duration.
    """

    classname: str
    name: str
    outcome: str
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        _check_text(self.classname, "classname", allow_empty=True)
        _check_text(self.name, "name")
        _check_text(self.outcome, "outcome")
        if self.outcome not in OUTCOMES:
            raise ValueError("unknown outcome")
        _check_tuple(self.durations, "durations")
        for duration in self.durations:
            _check_duration(duration)


@dataclass(frozen=True)
class CIRun:
    """One CI run: a unique, non-blank id and its JUnit XML report texts.

    ``reports`` is a non-empty tuple (for example one per shard).  Raises
    ``TypeError`` for wrong types and ``ValueError`` for empty values.
    """

    run_id: str
    reports: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_text(self.run_id, "run_id")
        _check_tuple(self.reports, "reports")
        if not self.reports:
            raise ValueError("reports must not be empty")
        for report in self.reports:
            _check_text(report, "report")


@dataclass(frozen=True)
class TriageEntry:
    """History of one executed test.

    ``outcomes`` is a tuple of ``(run_id, outcome)`` pairs, oldest first, with
    unique run ids and at least one outcome other than skipped.
    ``duration_p95`` is ``None`` when no time was recorded.  Raises
    ``TypeError`` for wrong types and ``ValueError`` for invalid content.
    """

    classname: str
    name: str
    outcomes: tuple[tuple[str, str], ...]
    duration_p95: Decimal | None = None

    def __post_init__(self) -> None:
        _check_text(self.classname, "classname", allow_empty=True)
        _check_text(self.name, "name")
        _check_tuple(self.outcomes, "outcomes")
        for pair in self.outcomes:
            _check_tuple(pair, "outcome pair")
            if len(pair) != 2:
                raise ValueError("outcome pair must have two items")
            _check_text(pair[0], "run_id")
            _check_text(pair[1], "outcome")
            if pair[1] not in OUTCOMES:
                raise ValueError("unknown outcome")
        if len({run_id for run_id, _ in self.outcomes}) != len(self.outcomes):
            raise ValueError("duplicate run_id in outcomes")
        if not self._executed():
            raise ValueError("outcomes must include an executed run")
        if self.duration_p95 is not None:
            _check_duration(self.duration_p95)

    def _executed(self) -> list[str]:
        return [outcome for _, outcome in self.outcomes if outcome != SKIPPED]

    @property
    def classification(self) -> str:
        """One of the four classification constants."""
        executed = self._executed()
        if all(outcome == PASSED for outcome in executed):
            return STABLE_PASS
        if all(outcome == FAILED for outcome in executed):
            return STABLE_FAIL
        if FLAKY_RUN not in executed:
            first_failure = executed.index(FAILED)
            if first_failure and PASSED not in executed[first_failure:]:
                return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction:
        """Cleanly passed runs over executed runs."""
        executed = self._executed()
        return Fraction(executed.count(PASSED), len(executed))

    @property
    def failure_count(self) -> int:
        """Number of failed or flaky runs."""
        return sum(outcome in (FAILED, FLAKY_RUN) for outcome in self._executed())

    @property
    def flakiness(self) -> Fraction:
        """Instability score from 0 to 1; see the module docstring."""
        if self.classification != FLAKY:
            return Fraction(0)
        executed = self._executed()
        passed = [outcome != FAILED for outcome in executed]
        changes = sum(a != b for a, b in zip(passed, passed[1:]))
        flaky_runs = executed.count(FLAKY_RUN)
        return Fraction(changes + flaky_runs, len(executed) - 1 + flaky_runs)


@dataclass(frozen=True)
class TriageReport:
    """Aggregated result of several runs.

    ``tests`` and ``skipped_only`` (``(classname, name)`` pairs) may be empty,
    as when every suite is empty; ``run_ids`` may not.  A test may appear only
    once.  Raises ``TypeError`` for wrong types and ``ValueError`` for invalid
    content, including outcomes whose runs are unknown or out of order.
    """

    run_ids: tuple[str, ...]
    tests: tuple[TriageEntry, ...]
    skipped_only: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_tuple(self.run_ids, "run_ids")
        _check_tuple(self.tests, "tests")
        _check_tuple(self.skipped_only, "skipped_only")
        for run_id in self.run_ids:
            _check_text(run_id, "run_id")
        if not self.run_ids or len(set(self.run_ids)) != len(self.run_ids):
            raise ValueError("run_ids must be non-empty and unique")
        order = {run_id: index for index, run_id in enumerate(self.run_ids)}
        keys: list[tuple[str, str]] = []
        for entry in self.tests:
            if not isinstance(entry, TriageEntry):
                raise TypeError("tests must contain TriageEntry")
            positions = [order.get(run_id, -1) for run_id, _ in entry.outcomes]
            if -1 in positions or positions != sorted(positions):
                raise ValueError("outcomes do not match run_ids")
            keys.append((entry.classname, entry.name))
        for pair in self.skipped_only:
            _check_tuple(pair, "skipped_only item")
            if len(pair) != 2:
                raise ValueError("skipped_only item must have two items")
            _check_text(pair[0], "classname", allow_empty=True)
            _check_text(pair[1], "name")
            keys.append(pair)
        if len(set(keys)) != len(keys):
            raise ValueError("a test appears more than once")


def _has_declaration(text: str) -> bool:
    """Whether the XML prolog holds a DOCTYPE or ENTITY declaration.

    Such declarations are only legal in the prolog, so the same words inside
    comments, CDATA or test output are not flagged.
    """
    position = 0
    while True:
        position = text.find("<", position)
        if position < 0:
            return False
        if text.startswith(("<!DOCTYPE", "<!ENTITY"), position):
            return True
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
        elif text.startswith("<?", position):
            end = text.find("?>", position + 2)
        else:
            return False
        if end < 0:
            return False
        position = end + 2


def _local_name(tag: str) -> str:
    """Return a tag without its ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str) -> Decimal:
    """Convert a ``time`` attribute to seconds, rounded to microseconds."""
    if not _TIME_RE.fullmatch(raw):
        raise JUnitParseError("testcase time is not a non-negative number")
    try:
        value = Decimal(raw.strip().replace(",", ""))
        if value > MAX_DURATION_SECONDS:
            raise JUnitParseError("testcase time is out of range")
        return value.quantize(
            _MICROSECOND, rounding=ROUND_HALF_EVEN, context=Context(prec=40)
        )
    except ArithmeticError:
        raise JUnitParseError("testcase time is out of range") from None


def _parse_case(element: ET.Element, suite_name: str) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILED_TAGS - {"rerunFailure", "rerunError"}:
        outcome = FAILED
    elif tags & _FLAKY_TAGS:
        outcome = FLAKY_RUN
    elif tags & _FAILED_TAGS:
        outcome = FAILED
    elif (
        "skipped" in tags
        or element.get("status", "").lower() in _NOT_RUN
        or element.get("result", "").lower() in _NOT_RUN
    ):
        outcome = SKIPPED
    else:
        outcome = PASSED
    raw_time = element.get("time")
    duration = None if raw_time is None else _parse_time(raw_time)
    durations = () if duration is None or outcome == SKIPPED else (duration,)
    classname = element.get("classname") or suite_name
    return CaseResult(classname, name, outcome, durations)


def _merge(cases: Iterable[CaseResult]) -> tuple[CaseResult, ...]:
    """Merge repeated tests, keeping first-appearance order."""
    grouped: dict[tuple[str, str], list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault((case.classname, case.name), []).append(case)
    merged = []
    for (classname, name), attempts in grouped.items():
        seen = {attempt.outcome for attempt in attempts}
        if FLAKY_RUN in seen or {PASSED, FAILED} <= seen:
            outcome = FLAKY_RUN
        else:
            outcome = next(o for o in (FAILED, PASSED, SKIPPED) if o in seen)
        durations = tuple(d for attempt in attempts for d in attempt.durations)
        merged.append(CaseResult(classname, name, outcome, durations))
    return tuple(merged)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into merged results, in document order.

    A leading byte-order mark is ignored.  A document with empty suites yields
    an empty tuple; an empty string is an error.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if it declares a DOCTYPE or ENTITY.
        JUnitParseError: if it is blank, malformed, has a non-JUnit root, a
            misplaced or unnamed testcase, or an invalid time.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise JUnitParseError("report is empty")
    if _has_declaration(text):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError, LookupError):
        raise JUnitParseError("malformed XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    stack: list[tuple[ET.Element, str]] = [(root, "")]
    while stack:
        element, suite_name = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_parse_case(element, suite_name))
            continue
        if tag == "testsuite":
            suite_name = element.get("name", "")
        children = []
        for child in element:
            child_tag = _local_name(child.tag)
            if child_tag == "testcase" and tag != "testsuite":
                raise JUnitParseError("testcase outside a testsuite")
            if child_tag in ("testsuite", "testcase"):
                children.append((child, suite_name))
        stack.extend(reversed(children))
    return _merge(cases)


def _p95(durations: list[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile, or ``None`` without data."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def _rank(entry: TriageEntry) -> tuple[Fraction, int, str, str]:
    """Sort key for triage order."""
    return (-entry.flakiness, -entry.failure_count, entry.classname, entry.name)


def aggregate_runs(runs: list[CIRun] | tuple[CIRun, ...]) -> TriageReport:
    """Aggregate CI runs, given oldest first, into a ranked report.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of :class:`CIRun`.
        ValueError: if ``runs`` is empty or repeats a run id.
        JUnitParseError: if any report is rejected by :func:`parse_junit_xml`.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not all(isinstance(run, CIRun) for run in runs):
        raise TypeError("runs must contain CIRun")
    if not runs:
        raise ValueError("runs must not be empty")
    run_ids = tuple(run.run_id for run in runs)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate run_id")

    outcomes: dict[tuple[str, str], list[tuple[str, str]]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for run in runs:
        for case in _merge(c for r in run.reports for c in parse_junit_xml(r)):
            key = (case.classname, case.name)
            outcomes.setdefault(key, []).append((run.run_id, case.outcome))
            durations.setdefault(key, []).extend(case.durations)

    entries: list[TriageEntry] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in outcomes.items():
        if all(outcome == SKIPPED for _, outcome in history):
            skipped_only.append(key)
        else:
            entries.append(TriageEntry(*key, tuple(history), _p95(durations[key])))
    return TriageReport(
        run_ids, tuple(sorted(entries, key=_rank)), tuple(sorted(skipped_only))
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration with six decimal places."""
    return None if value is None else f"{value:.6f}"


def to_json(report: TriageReport) -> str:
    """Render a report as JSON with sorted keys and a trailing newline.

    Tests appear in triage rank order.  Raises ``TypeError`` if ``report`` is
    not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    payload = {
        "run_ids": list(report.run_ids),
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
        "tests": [
            {
                "classification": entry.classification,
                "classname": entry.classname,
                "duration_p95": _seconds(entry.duration_p95),
                "failure_count": entry.failure_count,
                "flakiness": _ratio(entry.flakiness),
                "name": entry.name,
                "outcomes": [
                    {"outcome": outcome, "run_id": run_id}
                    for run_id, outcome in entry.outcomes
                ],
                "pass_rate": _ratio(entry.pass_rate),
            }
            for entry in sorted(report.tests, key=_rank)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text safe inside a Markdown table cell."""
    text = "".join(char if char.isprintable() else " " for char in text)
    text = re.sub(r"([\\`*_\[\]|])", r"\\\1", text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_markdown(report: TriageReport) -> str:
    """Render a report as a ranked Markdown table with a trailing newline.

    Never-executed tests are listed below it.  Raises ``TypeError`` if
    ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = [
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, entry in enumerate(sorted(report.tests, key=_rank), start=1):
        lines.append(
            f"| {rank} | {_cell(entry.classname)} | {_cell(entry.name)} "
            f"| {entry.classification} | {_ratio(entry.flakiness)} "
            f"| {entry.failure_count} | {_ratio(entry.pass_rate)} "
            f"| {_seconds(entry.duration_p95) or '-'} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped only:", ""]
        lines += [
            f"- {_cell(classname)} :: {_cell(name)}"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

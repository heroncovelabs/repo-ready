"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`analyze_runs` takes one JUnit XML document per CI run, oldest first, and
classifies every test, identified by ``(classname, name)``, from the runs that
executed it (skipped and absent runs are ignored):

- ``flaky``: a run contained both a pass and a failure of the test (duplicate
  ``<testcase>`` entries, or a Surefire ``<flakyFailure>``/``<flakyError>``),
  or outcomes differ across runs and are not a regression;
- ``stable_pass`` / ``stable_fail``: otherwise, every executed run agreed;
- ``newly_regressed``: otherwise, one or more passes followed only by failures.

Tests that never executed are listed separately as ``skipped_only``.

A run that has any failing entry for a test is a failed run for that test.
The pass rate is passed runs over executed runs.  The flakiness score of a
flaky test is ``(transitions + retried_runs) / (2 * executed_runs - 1)``, where
a transition is a change of outcome between consecutive executed runs; every
other class scores zero.  The duration p95 is the nearest-rank percentile of
the ``time`` values of all non-skipped entries, so it is an observed value.

Deliberate limits:

- documents are ``str``; the caller decodes files;
- any DOCTYPE (and therefore any ENTITY declaration) is rejected;
- the root must be ``<testsuites>`` or ``<testsuite>``, ``<testcase>`` must be a
  child of ``<testsuite>``, and suite-level ``<failure>``/``<error>`` elements
  are rejected because they cannot be attributed to a test;
- ``time`` is a non-negative decimal (exponent and comma digit grouping
  allowed) of at most :data:`MAX_TIME_CHARS` characters and
  :data:`MAX_TIME_PLACES` decimal places, no larger than :data:`MAX_SECONDS`.

XML namespaces are ignored.  Failure messages and captured output are dropped.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_SECONDS = Decimal(1_000_000_000)
MAX_TIME_CHARS = 64
MAX_TIME_PLACES = 30

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(
    r"\+?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_HISTORY_MARKS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_MARKDOWN_SPECIALS = re.compile(r"([\\`*_\[\]|~])")


class JUnitFlakinessError(ValueError):
    """Input is empty, malformed, unsupported or out of range."""


class UnsafeXMLError(JUnitFlakinessError):
    """The document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry.

    ``retried`` is true when the entry passed only after an in-run failure.
    ``duration`` is in seconds, or ``None`` if the entry has no ``time``.
    """

    classname: str
    name: str
    status: str
    duration: Decimal | None
    retried: bool = False


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test.

    ``outcomes`` holds one status per run, ``None`` where the test was absent,
    and must include a pass or a failure.  ``retried_runs`` counts runs with
    mixed results.

    Raises:
        TypeError: if a field has the wrong type.
        JUnitFlakinessError: if a field has an invalid value.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str | None, ...]
    retried_runs: int = 0
    duration_p95: Decimal | None = None

    def __post_init__(self) -> None:
        _check_key(self.classname, self.name)
        if not isinstance(self.outcomes, tuple):
            raise TypeError("outcomes must be a tuple")
        for outcome in self.outcomes:
            if outcome is not None and not isinstance(outcome, str):
                raise TypeError("each outcome must be a str or None")
            if outcome not in _HISTORY_MARKS:
                raise JUnitFlakinessError("unknown outcome status")
        if not self._executed():
            raise JUnitFlakinessError("outcomes must include a pass or a failure")
        if type(self.retried_runs) is not int:
            raise TypeError("retried_runs must be an int")
        if not 0 <= self.retried_runs <= len(self._executed()):
            raise JUnitFlakinessError("retried_runs is out of range")
        p95 = self.duration_p95
        if p95 is not None:
            if not isinstance(p95, Decimal):
                raise TypeError("duration_p95 must be a Decimal or None")
            _check_seconds(p95)

    def _executed(self) -> list[str]:
        return [item for item in self.outcomes if item in (PASSED, FAILED)]

    def _transitions(self) -> int:
        executed = self._executed()
        return sum(a != b for a, b in zip(executed, executed[1:]))

    @property
    def failures(self) -> int:
        """Number of failed runs."""
        return self._executed().count(FAILED)

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        executed = self._executed()
        return Fraction(executed.count(PASSED), len(executed))

    @property
    def classification(self) -> str:
        """One of the four classification constants."""
        executed = self._executed()
        if self.retried_runs:
            return FLAKY
        if FAILED not in executed:
            return STABLE_PASS
        if PASSED not in executed:
            return STABLE_FAIL
        if self._transitions() == 1 and executed[-1] == FAILED:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> Fraction:
        """Exact flakiness score between 0 and 1."""
        if self.classification != FLAKY:
            return Fraction(0)
        return Fraction(
            self._transitions() + self.retried_runs, 2 * len(self._executed()) - 1
        )


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` are ranked by flakiness then failure count (both descending),
    then class and name.  ``skipped_only`` holds sorted ``(classname, name)``
    pairs.  Both may be empty, as when every suite is empty.

    Raises:
        TypeError: if a field has the wrong type.
        JUnitFlakinessError: if ``run_count`` is below 1, a history length
            differs from it, or a test is listed twice.
    """

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise JUnitFlakinessError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestStats) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestStats")
        if not isinstance(self.skipped_only, tuple) or not all(
            isinstance(key, tuple) and len(key) == 2 for key in self.skipped_only
        ):
            raise TypeError("skipped_only must be a tuple of (classname, name)")
        for classname, name in self.skipped_only:
            _check_key(classname, name)
        if any(len(test.outcomes) != self.run_count for test in self.tests):
            raise JUnitFlakinessError("history length differs from run_count")
        keys = [(test.classname, test.name) for test in self.tests]
        keys.extend(self.skipped_only)
        if len(set(keys)) != len(keys):
            raise JUnitFlakinessError("a test is listed more than once")


def _check_key(classname: object, name: object) -> None:
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise JUnitFlakinessError("test name must not be blank")


def _check_seconds(value: Decimal) -> None:
    if not value.is_finite() or value.is_signed() or value > MAX_SECONDS:
        raise JUnitFlakinessError("duration is out of range")
    if value.as_tuple().exponent < -MAX_TIME_PLACES:
        raise JUnitFlakinessError("duration has too many decimal places")


def _parse_time(text: str | None) -> Decimal | None:
    if text is None:
        return None
    stripped = text.strip()
    if len(stripped) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(stripped):
        raise JUnitFlakinessError("testcase time is not a supported decimal")
    try:
        value = Decimal(stripped.replace(",", ""))
    except InvalidOperation:  # exponent beyond what Decimal can hold
        raise JUnitFlakinessError("testcase time is out of range") from None
    _check_seconds(value)
    return value


def _reject_declarations(text: str) -> None:
    """Reject a ``<!...`` declaration in the prolog, the only legal place."""
    position = 0
    while True:
        # Expat may skip a further BOM, so never let one hide a declaration.
        while position < len(text) and text[position] in f" \t\r\n{_BOM}":
            position += 1
        if text.startswith("<!--", position):
            opener, closer = "<!--", "-->"
        elif text.startswith("<?", position):
            opener, closer = "<?", "?>"
        elif text.startswith("<!", position):
            raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not supported")
        else:
            return
        end = text.find(closer, position + len(opener))
        if end < 0:
            return  # unterminated: the XML parser reports it
        position = end + len(closer)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _case_result(element: ET.Element) -> CaseResult:
    classname = element.get("classname", "")
    name = element.get("name", "")
    _check_key(classname, name)
    tags = {_local_name(child.tag) for child in element}
    retried = False
    if tags & {"failure", "error", "rerunFailure", "rerunError"}:
        status = FAILED
    elif "skipped" in tags:
        status = SKIPPED
    else:
        status = PASSED
        retried = bool(tags & {"flakyFailure", "flakyError"})
    duration = _parse_time(element.get("time"))
    return CaseResult(classname, name, status, duration, retried)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    Blank text is rejected; a document with empty suites returns ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document declares a DOCTYPE or ENTITY.
        JUnitFlakinessError: if the document is blank, malformed, not JUnit
            shaped, or has a blank test name or unsupported ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitFlakinessError("JUnit XML document is empty")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitFlakinessError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError("root element must be testsuites or testsuite")

    parents = {child: parent for parent in root.iter() for child in parent}
    cases: list[CaseResult] = []
    for element in root.iter():
        if element is root:
            continue
        tag = _local_name(element.tag)
        parent = _local_name(parents[element].tag)
        if (
            tag == "testsuites"
            or (tag == "testsuite" and parent not in ("testsuites", "testsuite"))
            or (tag == "testcase" and parent != "testsuite")
        ):
            raise JUnitFlakinessError(f"misplaced <{tag}> element")
        if tag in ("failure", "error") and parent in ("testsuites", "testsuite"):
            raise JUnitFlakinessError("suite-level failures are not supported")
        if tag == "testcase":
            cases.append(_case_result(element))
    return tuple(cases)


def _rank_key(test: TestStats) -> tuple[Fraction, int, str, str]:
    return (-test.flakiness, -test.failures, test.classname, test.name)


def analyze_runs(runs: list[str] | tuple[str, ...]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) into a ranked report.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of strings.
        UnsafeXMLError: if a document declares a DOCTYPE or ENTITY.
        JUnitFlakinessError: if ``runs`` is empty or a document is invalid
            (see :func:`parse_junit_xml`).
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple of str")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("each run must be a str")
    if not runs:
        raise JUnitFlakinessError("runs must not be empty")

    histories: dict[tuple[str, str], list[list[CaseResult]]] = {}
    for index, document in enumerate(runs):
        for case in parse_junit_xml(document):
            key = (case.classname, case.name)
            history = histories.setdefault(key, [[] for _ in runs])
            history[index].append(case)

    tests: list[TestStats] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in sorted(histories.items()):
        outcomes: list[str | None] = []
        retried_runs = 0
        durations: list[Decimal] = []
        for entries in history:
            statuses = {entry.status for entry in entries}
            outcomes.append(
                next((s for s in (FAILED, PASSED, SKIPPED) if s in statuses), None)
            )
            retried_runs += any(e.retried for e in entries) or (
                {PASSED, FAILED} <= statuses
            )
            durations.extend(
                e.duration
                for e in entries
                if e.status != SKIPPED and e.duration is not None
            )
        if PASSED not in outcomes and FAILED not in outcomes:
            skipped_only.append(key)
            continue
        durations.sort()
        rank = (95 * len(durations) + 99) // 100
        p95 = durations[rank - 1] if durations else None
        tests.append(TestStats(*key, tuple(outcomes), retried_runs, p95))

    return FlakinessReport(
        len(runs), tuple(sorted(tests, key=_rank_key)), tuple(skipped_only)
    )


def _ratio(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def _history(test: TestStats) -> str:
    return "".join(_HISTORY_MARKS[item] for item in test.outcomes)


def to_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys and tests in rank order.

    Ratios are ``"numerator/denominator"`` strings and durations decimal
    strings (or ``null``), so no precision is lost.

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
                "failures": test.failures,
                "pass_rate": _ratio(test.pass_rate),
                "duration_p95": _seconds(test.duration_p95),
                "history": _history(test),
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape text so it stays literal inside one Markdown table cell."""
    text = _MARKDOWN_SPECIALS.sub(r"\\\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("\r", "&#13;").replace("\n", "&#10;")


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a ranked Markdown triage table.

    History marks are ``P`` passed, ``F`` failed, ``S`` skipped, ``-`` absent.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1):
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.classification} | {_ratio(test.flakiness)} "
            f"| {test.failures} | {_ratio(test.pass_rate)} "
            f"| {_seconds(test.duration_p95) or 'n/a'} | {_history(test)} |"
        )
    if report.skipped_only:
        lines.extend(["", "## Skipped only", "", "| Class | Test |", "| --- | --- |"])
        lines.extend(
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        )
    return "\n".join(lines) + "\n"

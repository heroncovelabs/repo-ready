"""Classify flaky tests across an ordered series of CI JUnit XML reports.

Each CI run is one JUnit XML document (``str`` or ``bytes``), oldest first.
:func:`classify_runs` aggregates them and :func:`render_json` and
:func:`render_markdown` turn the result into deterministic triage tables.

Parsing uses :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE>`` or ``<!ENTITY>``
declaration is rejected before the parser sees the document.  Failure messages
and captured output are dropped, and errors never quote document content.

Format handling:

- the root is ``<testsuites>`` or ``<testsuite>``; suites may nest and XML
  namespaces are ignored;
- ``<failure>``/``<error>`` mean failed, ``<skipped>`` (or a ``status`` or
  ``result`` of skipped, notrun, disabled or suppressed) means skipped;
- Surefire ``<flakyFailure>``/``<flakyError>`` mean the run was flaky, and
  ``<rerunFailure>``/``<rerunError>`` mean it failed;
- a ``<failure>``/``<error>`` directly under a suite is reported as a failed
  test named ``[suite failure]``;
- a test is identified by ``(classname, name)``, with the suite name standing
  in for a missing classname.  Repeats of a test within one run are combined:
  a mix of passing and failing attempts makes that run flaky.

Classification uses only the runs in which a test executed (skipped and absent
runs are ignored):

- ``flaky``: any run was itself flaky, or results changed in any way other
  than the one below (including a failure that was later fixed);
- ``newly_regressed``: one or more passes followed only by failures;
- ``stable_pass`` / ``stable_fail``: every run passed / failed.

Tests that never executed have no classification and are listed separately.
The pass rate is clean passes over executed runs.  The duration p95 is the
nearest-rank percentile of all non-skipped ``time`` values.  Flakiness is zero
unless a test is flaky; otherwise it is the fraction of adjacent observations
that differ, a flaky run counting as a failure followed by a pass.

Deliberate limits: a ``time`` value is at most :data:`MAX_DURATION_CHARS`
characters, between 0 and :data:`MAX_DURATION_SECONDS`, with at most
:data:`MAX_DURATION_PLACES` decimal places (commas are accepted only as
thousands separators).  Empty documents are rejected; suites without test
cases are accepted.
"""

from __future__ import annotations

import codecs
import json
import re
import xml.etree.ElementTree as ET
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

SUITE_FAILURE_NAME = "[suite failure]"
MAX_DURATION_CHARS = 64
MAX_DURATION_SECONDS = Decimal("1000000000")
MAX_DURATION_PLACES = 30

_CASE_OUTCOMES = (PASSED, FAILED, SKIPPED, FLAKY_RUN)
_RUN_STATES = (*_CASE_OUTCOMES, ABSENT)
_SKIP_STATUSES = frozenset({"skipped", "notrun", "disabled", "suppressed"})
_DURATION_RE = re.compile(
    r"\+?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
    re.ASCII,
)
_ENCODING_RE = re.compile(
    rb"""\A<\?xml[^>]*?\sencoding\s*=\s*["']([A-Za-z][A-Za-z0-9._-]*)["']"""
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~#!])")


class JUnitParseError(ValueError):
    """A document is empty, unsafe, malformed or not a JUnit report."""


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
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
    if not value.is_finite() or value < 0 or value > MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")
    if value and value.as_tuple().exponent < -MAX_DURATION_PLACES:
        raise ValueError("duration has too many decimal places")


@dataclass(frozen=True)
class CaseResult:
    """One test result from one report.

    ``classname`` may be empty.  ``outcome`` is passed, failed, skipped or
    flaky.  Raises ``TypeError`` for wrong types and ``ValueError`` for a blank
    name, unknown outcome or out-of-range duration.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _CASE_OUTCOMES:
            raise ValueError("unknown outcome")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestTriage:
    """The history of one test, one state per run, oldest first.

    ``classname`` may be empty.  Raises ``TypeError`` for wrong types and
    ``ValueError`` for a blank name, an empty, all-absent or unknown history,
    or an invalid duration (including one for a test that never executed).
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    history: tuple[str, ...]
    duration_p95: Decimal | None = None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.history, tuple) or not all(
            isinstance(state, str) for state in self.history
        ):
            raise TypeError("history must be a tuple of str")
        if any(state not in _RUN_STATES for state in self.history):
            raise ValueError("unknown state in history")
        if all(state == ABSENT for state in self.history):
            raise ValueError("history must contain the test at least once")
        _check_duration(self.duration_p95)
        if self.duration_p95 is not None and not self._executed():
            raise ValueError("a test that never executed cannot have a duration")

    def _executed(self) -> list[str]:
        return [s for s in self.history if s in (PASSED, FAILED, FLAKY_RUN)]

    @property
    def executed_runs(self) -> int:
        """Number of runs in which the test executed."""
        return len(self._executed())

    @property
    def failure_count(self) -> int:
        """Number of runs with at least one failing attempt."""
        return self.history.count(FAILED) + self.history.count(FLAKY_RUN)

    @property
    def classification(self) -> str | None:
        """The triage class, or ``None`` if the test never executed."""
        states = self._executed()
        if not states:
            return None
        if FLAKY_RUN in states:
            return FLAKY
        if FAILED not in states:
            return STABLE_PASS
        if PASSED not in states:
            return STABLE_FAIL
        first_failure = states.index(FAILED)
        if PASSED not in states[first_failure:]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact clean-pass rate, or ``None`` if the test never executed."""
        executed = self.executed_runs
        return Fraction(self.history.count(PASSED), executed) if executed else None

    @property
    def flakiness(self) -> Fraction:
        """Exact flakiness score between 0 and 1."""
        if self.classification != FLAKY:
            return Fraction(0)
        seen: list[str] = []
        for state in self._executed():
            seen.extend((FAILED, PASSED) if state == FLAKY_RUN else (state,))
        flips = sum(a != b for a, b in zip(seen, seen[1:]))
        return Fraction(flips, len(seen) - 1)


@dataclass(frozen=True)
class TriageReport:
    """Aggregated histories for ``run_count`` runs.

    ``tests`` may be empty (all suites were empty).  Raises ``TypeError`` for
    wrong types and ``ValueError`` if ``run_count`` is below 1, a history has a
    different length or a test identity is repeated.
    """

    run_count: int
    tests: tuple[TestTriage, ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestTriage) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestTriage")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if any(len(test.history) != self.run_count for test in self.tests):
            raise ValueError("every history must have run_count entries")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("test identities must be unique")

    @property
    def ranked(self) -> tuple[TestTriage, ...]:
        """Executed tests by flakiness, then failure count, then identity."""
        return tuple(
            sorted(
                (t for t in self.tests if t.executed_runs),
                key=lambda t: (-t.flakiness, -t.failure_count, t.classname, t.name),
            )
        )

    @property
    def never_executed(self) -> tuple[TestTriage, ...]:
        """Tests that were only ever skipped, sorted by identity."""
        return tuple(
            sorted(
                (t for t in self.tests if not t.executed_runs),
                key=lambda t: (t.classname, t.name),
            )
        )


def _decode(document: str | bytes) -> str:
    """Return the document as text, honouring BOMs and declared encodings."""
    if isinstance(document, str):
        return document.removeprefix("\ufeff")
    for bom, encoding in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (b"\x00\x00\x00<", "utf-32-be"),
        (b"<\x00\x00\x00", "utf-32-le"),
        (b"\x00<", "utf-16-be"),
        (b"<\x00", "utf-16-le"),
    ):
        if document.startswith(bom):
            break
    else:
        match = _ENCODING_RE.match(document)
        encoding = match.group(1).decode("ascii") if match else "utf-8"
    try:
        return document.decode(encoding)
    except (LookupError, ValueError):
        raise JUnitParseError("document cannot be decoded") from None


def _reject_declarations(text: str) -> None:
    """Reject DTD declarations, which are only legal in the XML prolog."""
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<?", position):
            opening, closing = "<?", "?>"
        elif text.startswith("<!--", position):
            opening, closing = "<!--", "-->"
        elif text.startswith("<!", position):
            raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
        else:
            return
        end = text.find(closing, position + len(opening))
        if end < 0:
            return  # unterminated: the XML parser rejects it
        position = end + len(closing)


def _local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute exactly."""
    if raw is None:
        return None
    text = raw.strip()
    if len(text) > MAX_DURATION_CHARS or not _DURATION_RE.fullmatch(text):
        raise JUnitParseError("invalid time attribute")
    try:
        value = Decimal(text.replace(",", ""))
        _check_duration(value)
    except (ArithmeticError, ValueError):
        raise JUnitParseError("time attribute is out of range") from None
    return value if value else Decimal(0)


def _case(element: ET.Element, suite_name: str) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = {_local_name(child) for child in element}
    markers = {element.get("status", "").lower(), element.get("result", "").lower()}
    if tags & {"failure", "error"}:
        outcome = FAILED
    elif tags & {"flakyFailure", "flakyError"}:
        outcome = FLAKY_RUN
    elif tags & {"rerunFailure", "rerunError"}:
        outcome = FAILED
    elif "skipped" in tags or markers & _SKIP_STATUSES:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(
        element.get("classname") or suite_name,
        name,
        outcome,
        _duration(element.get("time")),
    )


def parse_junit_report(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its results in document order.

    Suites without test cases yield an empty tuple.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        JUnitParseError: if it is empty, undecodable, declares a DOCTYPE or
            ENTITY, is not well-formed, has an unexpected structure, or has a
            nameless test case or invalid ``time``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    text = _decode(document)
    if not text.strip():
        raise JUnitParseError("document is empty")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, LookupError, ValueError):
        raise JUnitParseError("malformed XML") from None
    if _local_name(root) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root must be testsuites or testsuite")

    results: list[CaseResult] = []
    # An explicit stack keeps arbitrarily deep suite nesting safe.
    stack: list[tuple[ET.Element, str, str]] = [(root, "", "")]
    while stack:
        element, parent_tag, suite_name = stack.pop()
        tag = _local_name(element)
        if tag == "testcase":
            if parent_tag != "testsuite":
                raise JUnitParseError("testcase outside a testsuite")
            results.append(_case(element, suite_name))
        elif tag == "testsuite":
            if parent_tag not in ("", "testsuites", "testsuite"):
                raise JUnitParseError("misplaced testsuite")
            suite_name = element.get("name", "")
        elif tag in ("failure", "error") and parent_tag == "testsuite":
            results.append(CaseResult(suite_name, SUITE_FAILURE_NAME, FAILED))
        stack.extend(
            (child, tag, suite_name)
            for child in reversed(element)
            # Failure details belong to their test case and are not inspected.
            if not (tag == "testcase" and _local_name(child) != "testcase")
        )
    return tuple(results)


def _run_state(outcomes: set[str]) -> str:
    """Combine all attempts of one test within one run."""
    executed = outcomes - {SKIPPED}
    if not executed:
        return SKIPPED
    return executed.pop() if len(executed) == 1 else FLAKY_RUN


def _p95(samples: list[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not samples:
        return None
    return sorted(samples)[(95 * len(samples) + 99) // 100 - 1]


def classify_runs(
    runs: list[str | bytes] | tuple[str | bytes, ...],
) -> TriageReport:
    """Aggregate ordered CI runs (oldest first), one JUnit document each.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of ``str``/``bytes``.
        ValueError: if ``runs`` is empty.
        JUnitParseError: if any document is rejected; the message names its
            zero-based run index.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not all(isinstance(run, (str, bytes)) for run in runs):
        raise TypeError("every run must be str or bytes")
    if not runs:
        raise ValueError("runs must not be empty")

    histories: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, document in enumerate(runs):
        try:
            results = parse_junit_report(document)
        except JUnitParseError as exc:
            raise JUnitParseError(f"run {index}: {exc}") from None
        attempts: dict[tuple[str, str], set[str]] = {}
        for result in results:
            key = (result.classname, result.name)
            attempts.setdefault(key, set()).add(result.outcome)
            samples = durations.setdefault(key, [])
            if result.outcome != SKIPPED and result.duration is not None:
                samples.append(result.duration)
        for key, outcomes in attempts.items():
            history = histories.setdefault(key, [ABSENT] * len(runs))
            history[index] = _run_state(outcomes)

    return TriageReport(
        len(runs),
        tuple(
            TestTriage(*key, tuple(histories[key]), _p95(durations[key]))
            for key in sorted(histories)
        ),
    )


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _duration_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value.copy_abs(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: TriageReport) -> str:
    """Render the report as sorted-key JSON ending in a newline.

    ``tests`` is in rank order.  Rates and scores are reduced ``"n/d"`` strings
    and durations are exact decimal strings (or ``null``).

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    tests = [
        {
            "rank": rank,
            "classname": test.classname,
            "name": test.name,
            "classification": test.classification,
            "flakiness": _fraction_text(test.flakiness),
            "failure_count": test.failure_count,
            "executed_runs": test.executed_runs,
            "pass_rate": _fraction_text(test.pass_rate),
            "duration_p95_seconds": _duration_text(test.duration_p95),
            "history": list(test.history),
        }
        for rank, test in enumerate(report.ranked, start=1)
    ]
    skipped = [
        {"classname": t.classname, "name": t.name, "history": list(t.history)}
        for t in report.never_executed
    ]
    payload = {"run_count": report.run_count, "tests": tests, "skipped_tests": skipped}
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(value: str) -> str:
    """Make untrusted text safe inside a Markdown table cell."""
    visible = "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
        for c in value
    )
    escaped = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", visible)
    return escaped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(report: TriageReport) -> str:
    """Render the ranked triage table, plus a table of never-executed tests.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = ["# Flaky test triage", "", f"Runs analysed: {report.run_count}", ""]
    if report.ranked:
        lines.append(
            "| Rank | Class | Test | Classification | Flakiness | Failures "
            "| Pass rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.ranked, start=1):
            duration = _duration_text(test.duration_p95)
            lines.append(
                f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
                f"| {test.classification} | {_fraction_text(test.flakiness)} "
                f"| {test.failure_count} | {_fraction_text(test.pass_rate)} "
                f"| {'-' if duration is None else duration} |"
            )
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines += ["", "## Never executed", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} |" for t in report.never_executed
        ]
    return "\n".join(lines) + "\n"

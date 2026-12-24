"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one report, :func:`classify_runs` aggregates
ordered CI runs (oldest first), and :func:`render_json` /
:func:`render_markdown` emit triage tables.

A test is identified by its ``(classname, name)`` pair.  Each run gives it one
outcome: ``passed``, ``failed``, ``flaky`` (both passed and failed within the
run: repeated ``<testcase>`` entries, or Surefire ``<flakyFailure>`` /
``<flakyError>``), ``skipped`` or ``absent``.  Only passed, failed and flaky
runs are *executed*.  Classification of executed runs:

- ``stable_pass``: every run passed;
- ``stable_fail``: every run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, including a failure that later recovered.

Tests never executed have no classification and are listed as skipped-only.
The pass rate is clean passes over executed runs; the failure count is the
executed runs containing a failure (failed or flaky).  The flakiness score is
zero unless the test is ``flaky``; then it is the share of adjacent pass/fail
observations that differ, a flaky run counting as a failure then a pass.
The p95 duration is the nearest-rank percentile of all non-skipped ``time``
values.

Documents containing a DOCTYPE or ENTITY declaration are rejected before
parsing.  The same text inside comments, CDATA or processing instructions is
harmless and allowed.  Failure messages and captured output are discarded.

Deliberate limits: the root must be ``<testsuites>`` or ``<testsuite>``
(namespaces are ignored).  A ``time`` value is a non-negative decimal number
of at most :data:`MAX_TIME_CHARS` characters, with an optional exponent of one
or two digits, no greater than :data:`MAX_DURATION_SECONDS`; thousands
separators are not supported.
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
FLAKY_RUN = "flaky"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_TIME_CHARS = 32
MAX_DURATION_SECONDS = Decimal(1_000_000_000)

_CASE_OUTCOMES = (PASSED, FAILED, FLAKY_RUN, SKIPPED)
_RUN_OUTCOMES = (*_CASE_OUTCOMES, ABSENT)
_HISTORY = {PASSED: "P", FAILED: "F", FLAKY_RUN: "X", SKIPPED: "S", ABSENT: "-"}

# Comments, CDATA and processing instructions are consumed whole (to the end of
# input if unterminated), so only real declarations reach the capture group.
_DECLARATION_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)"
    r"|(<!(?:DOCTYPE|ENTITY))",
    re.DOTALL,
)
_ENCODING_RE = re.compile(
    rb"\A<\?xml[^>]*?\sencoding\s*=\s*[\"']([A-Za-z][A-Za-z0-9._\-]*)[\"']"
)
_TIME_RE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?", re.ASCII)


def _check_identity(classname: object, name: object) -> None:
    """Validate a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


def _check_duration(value: object) -> None:
    """Validate an optional duration in seconds."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry.

    ``classname`` may be empty; ``name`` may not be blank.  ``duration`` is in
    seconds, or ``None`` when the report gives no time.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field has an invalid value.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a str")
        if self.outcome not in _CASE_OUTCOMES:
            raise ValueError("unknown case outcome")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestTriage:
    """The history of one test, with one outcome per run, oldest first.

    ``p95_duration`` must be ``None`` for a test that was never executed.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field has an invalid value, or ``outcomes`` is empty
            or entirely ``absent``.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str, ...]
    p95_duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.outcomes, tuple) or not all(
            isinstance(item, str) for item in self.outcomes
        ):
            raise TypeError("outcomes must be a tuple of str")
        if any(item not in _RUN_OUTCOMES for item in self.outcomes):
            raise ValueError("unknown run outcome")
        if all(item == ABSENT for item in self.outcomes):
            raise ValueError("outcomes must record at least one appearance")
        _check_duration(self.p95_duration)
        if self.p95_duration is not None and not self.executed:
            raise ValueError("a never-executed test cannot have a duration")

    @property
    def executed(self) -> tuple[str, ...]:
        """Outcomes of the runs that actually executed the test."""
        return tuple(o for o in self.outcomes if o not in (SKIPPED, ABSENT))

    @property
    def classification(self) -> str | None:
        """The category, or ``None`` if the test was never executed."""
        executed = self.executed
        if not executed:
            return None
        kinds = set(executed)
        if kinds == {PASSED}:
            return STABLE_PASS
        if kinds == {FAILED}:
            return STABLE_FAIL
        if kinds == {PASSED, FAILED}:
            first_failure = executed.index(FAILED)
            if PASSED not in executed[first_failure:]:
                return NEWLY_REGRESSED
        return FLAKY

    @property
    def failure_count(self) -> int:
        """Number of executed runs containing a failure."""
        return sum(o != PASSED for o in self.executed)

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact clean-pass share, or ``None`` if never executed."""
        total = len(self.executed)
        if not total:
            return None
        return Fraction(total - self.failure_count, total)

    @property
    def flakiness(self) -> Fraction:
        """Exact flakiness score between 0 and 1."""
        if self.classification != FLAKY:
            return Fraction(0)
        seen: list[str] = []
        for outcome in self.executed:
            seen.extend((FAILED, PASSED) if outcome == FLAKY_RUN else (outcome,))
        flips = sum(a != b for a, b in zip(seen, seen[1:]))
        # A flaky test always has at least two observations.
        return Fraction(flips, len(seen) - 1)


@dataclass(frozen=True)
class TriageReport:
    """Aggregated histories of all tests over ``run_count`` runs.

    ``tests`` may be empty (every suite was empty).

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is below 1, a history length differs from
            it, or a test identity is repeated.
    """

    run_count: int
    tests: tuple[TestTriage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestTriage) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestTriage")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if any(len(test.outcomes) != self.run_count for test in self.tests):
            raise ValueError("each history must have one outcome per run")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("test identities must be unique")

    @property
    def ranked(self) -> tuple[TestTriage, ...]:
        """Executed tests by flakiness, failure count (both descending), identity."""
        return tuple(
            sorted(
                (t for t in self.tests if t.executed),
                key=lambda t: (-t.flakiness, -t.failure_count, t.classname, t.name),
            )
        )

    @property
    def skipped_only(self) -> tuple[TestTriage, ...]:
        """Never-executed tests, sorted by identity."""
        return tuple(
            sorted(
                (t for t in self.tests if not t.executed),
                key=lambda t: (t.classname, t.name),
            )
        )


def _decode(data: bytes) -> str:
    """Decode an XML document so that the scanned text is the parsed text."""
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encoding = "utf-32"
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    elif data.startswith(b"<\x00\x00\x00"):
        encoding = "utf-32-le"
    elif data.startswith(b"\x00\x00\x00<"):
        encoding = "utf-32-be"
    elif data.startswith(b"<\x00"):
        encoding = "utf-16-le"
    elif data.startswith(b"\x00<"):
        encoding = "utf-16-be"
    else:
        declared = _ENCODING_RE.match(data)
        encoding = declared.group(1).decode("ascii") if declared else "utf-8-sig"
    try:
        return data.decode(encoding)
    except (LookupError, UnicodeError):
        raise ValueError("JUnit XML cannot be decoded") from None


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute exactly."""
    if raw is None:
        return None
    text = raw.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise ValueError("testcase has a malformed time value")
    value = Decimal(text)
    _check_duration(value)
    return value


def _case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name")
    if name is None:
        raise ValueError("testcase is missing its name")
    tags = {_local_name(child.tag) for child in element}
    if tags & {"failure", "error"}:
        outcome = FAILED
    elif "skipped" in tags or element.get("status") == "notrun":
        outcome = SKIPPED
    elif tags & {"flakyFailure", "flakyError"}:
        outcome = FLAKY_RUN
    else:
        outcome = PASSED
    return CaseResult(
        element.get("classname", ""), name, outcome, _duration(element.get("time"))
    )


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its cases, in document order.

    ``bytes`` are decoded from their byte-order mark or declared encoding
    (default UTF-8).  Empty input is an error, but a report with empty suites
    is valid and returns ``()``.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        ValueError: if it is empty, undecodable, malformed, declares a DOCTYPE
            or ENTITY, has another root element, or has a test case with a
            missing or blank name or an invalid time.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    text = _decode(document) if isinstance(document, bytes) else document
    text = text.removeprefix("\ufeff")
    if not text.strip():
        raise ValueError("JUnit XML document is empty")
    if any(match.group(1) for match in _DECLARATION_RE.finditer(text)):
        raise ValueError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeError):
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")
    return tuple(
        _case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcome(outcomes: set[str]) -> str:
    """Combine the outcomes of one test's entries within a run."""
    if FLAKY_RUN in outcomes or {PASSED, FAILED} <= outcomes:
        return FLAKY_RUN
    for outcome in (FAILED, PASSED):
        if outcome in outcomes:
            return outcome
    return SKIPPED


def _p95(durations: list[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def classify_runs(
    runs: Sequence[str | bytes | Sequence[str | bytes]],
) -> TriageReport:
    """Aggregate ordered CI runs, oldest first.

    ``runs`` is a list or tuple.  Each run is one report, or a non-empty list
    or tuple of reports (shards) belonging to that run.  Reports with empty
    suites are allowed; an empty ``runs`` or run is not.

    Raises:
        TypeError: if ``runs``, a run or a report has the wrong type.
        ValueError: if ``runs`` or a run is empty, or a report is invalid
            (see :func:`parse_junit_xml`).
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not runs:
        raise ValueError("runs must not be empty")
    histories: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, run in enumerate(runs):
        documents = (run,) if isinstance(run, (str, bytes)) else run
        if not isinstance(documents, (list, tuple)):
            raise TypeError("each run must be a report or a list or tuple of them")
        if not documents:
            raise ValueError("a run must contain at least one report")
        seen: dict[tuple[str, str], set[str]] = {}
        for document in documents:
            for case in parse_junit_xml(document):
                key = (case.classname, case.name)
                seen.setdefault(key, set()).add(case.outcome)
                samples = durations.setdefault(key, [])
                if case.outcome != SKIPPED and case.duration is not None:
                    samples.append(case.duration)
        for key, outcomes in seen.items():
            history = histories.setdefault(key, [ABSENT] * len(runs))
            history[index] = _run_outcome(outcomes)
    return TriageReport(
        run_count=len(runs),
        tests=tuple(
            TestTriage(*key, tuple(histories[key]), _p95(durations[key]))
            for key in sorted(histories)
        ),
    )


def _ratio(value: Fraction) -> str:
    """Format an exact ratio as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    text = format(value.copy_abs(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: TriageReport) -> str:
    """Render a report as deterministic JSON with sorted keys.

    ``tests`` is in rank order; ratios are ``"n/d"`` strings and durations are
    decimal strings or ``null``.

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
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "flakiness": _ratio(test.flakiness),
                "failure_count": test.failure_count,
                "executed_runs": len(test.executed),
                "pass_rate": _ratio(test.pass_rate),
                "p95_duration_seconds": _seconds(test.p95_duration),
                "outcomes": list(test.outcomes),
            }
            for rank, test in enumerate(report.ranked, start=1)
        ],
        "skipped_only": [
            {
                "classname": test.classname,
                "name": test.name,
                "outcomes": list(test.outcomes),
            }
            for test in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe inside a Markdown table cell."""
    pieces = []
    for char in text:
        if not char.isprintable():
            char = char.encode("unicode_escape").decode("ascii")
        for raw in char:
            if raw in "\\`*_[]|~":
                pieces.append("\\" + raw)
            else:
                pieces.append({"&": "&amp;", "<": "&lt;", ">": "&gt;"}.get(raw, raw))
    return "".join(pieces)


def render_markdown(report: TriageReport) -> str:
    """Render a report as a deterministic Markdown triage table.

    History letters, oldest first: ``P`` passed, ``F`` failed, ``X`` flaky
    within the run, ``S`` skipped, ``-`` absent.  Skipped-only tests get a
    second table.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.ranked, start=1):
        history = "".join(_HISTORY[o] for o in test.outcomes)
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.classification} | {_ratio(test.flakiness)} "
            f"| {test.failure_count} | {_ratio(test.pass_rate)} "
            f"| {_seconds(test.p95_duration) or 'n/a'} | {history} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} |" for t in report.skipped_only
        ]
    return "\n".join(lines) + "\n"

"""Aggregate JUnit XML reports from ordered CI runs and triage flaky tests.

:func:`analyze_runs` takes one JUnit XML document per CI run, oldest first.
A test is identified by ``(classname, name)``, taken verbatim.

Each ``<testcase>`` yields a sequence of attempts (``True`` means passed):

- ``<failure>``/``<error>``: one failed attempt, plus one for each
  ``rerunFailure``, ``rerunError``, ``flakyFailure`` or ``flakyError`` child;
- otherwise ``rerunFailure``/``rerunError`` alone: one failed attempt each;
- otherwise ``<skipped>``, ``status="notrun"`` or ``result="skipped"`` or
  ``"suppressed"``: skipped (no attempts);
- otherwise one passed attempt, preceded by one failed attempt for each
  ``flakyFailure``/``flakyError`` child.

Repeated ``<testcase>`` entries for one test in a run are further attempts, in
document order.  Skips and runs without the test are ignored when classifying:

- ``stable_pass``: every attempt passed;
- ``stable_fail``: every attempt failed;
- ``newly_regressed``: one or more passing runs followed only by failing runs,
  with no run containing both outcomes;
- ``flaky``: every other mix, including a recovery from failure.

Tests that were only ever skipped have no classification and are listed
separately.  The pass rate is passed attempts over all attempts, as an exact
fraction.  The p95 duration is the nearest-rank percentile of the ``time``
attributes of non-skipped entries.  Flakiness is the number of pass/fail
transitions between consecutive attempts of a ``flaky`` test (otherwise 0).
Tests are ranked by flakiness, then failure count (both descending), then
classname and name.

Deliberate limits: documents are ``str`` (the caller decodes files), at most
:data:`MAX_XML_CHARS` characters; 1 to :data:`MAX_RUNS` runs; one document per
run; suite names are not part of a test's identity; ``time`` is at most
:data:`MAX_TIME_CHARS` characters and :data:`MAX_DURATION` seconds.  The root
must be ``<testsuites>`` or ``<testsuite>`` (namespaces are ignored).  Any
DOCTYPE, ENTITY or other markup declaration is rejected before parsing.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

MAX_RUNS = 1000
MAX_XML_CHARS = 10_000_000
MAX_TIME_CHARS = 32
MAX_DURATION = Decimal(1_000_000_000)

# Comments, CDATA sections and processing instructions are consumed whole, so
# the group only matches declarations (or unterminated constructs).
_MARKUP_RE = re.compile(
    r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|(<!|<\?)", re.DOTALL
)
_TIME_RE = re.compile(
    r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?|\d{1,3}(?:,\d{3})+(?:\.\d*)?",
    re.ASCII,
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|&~])")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _check_names(classname: object, name: object) -> None:
    """Validate a test identity; ``classname`` may be empty."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be empty")


def _check_duration(value: object) -> None:
    """Validate an optional duration in seconds."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError("duration must be a Decimal or None")
    if not value.is_finite() or not 0 <= value <= MAX_DURATION:
        raise ValueError("duration is out of range")


def _check_count(value: object, label: str) -> None:
    """Validate a non-negative integer."""
    if type(value) is not int:
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` entry; empty ``attempts`` means it was skipped.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is empty or the duration is out of range.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    attempts: tuple[bool, ...]
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        if not isinstance(self.attempts, tuple) or not all(
            isinstance(attempt, bool) for attempt in self.attempts
        ):
            raise TypeError("attempts must be a tuple of bool")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestSummary:
    """Aggregated history of one test that was executed at least once.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty, unknown or out of range, or there are
            no attempts.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passes: int
    failures: int
    skipped_runs: int
    flakiness: int
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if self.classification not in CLASSIFICATIONS:
            raise ValueError("unknown classification")
        for label in ("passes", "failures", "skipped_runs", "flakiness"):
            _check_count(getattr(self, label), label)
        if self.passes + self.failures == 0:
            raise ValueError("a summary needs at least one attempt")
        _check_duration(self.duration_p95)

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of attempts that passed."""
        return Fraction(self.passes, self.passes + self.failures)


@dataclass(frozen=True)
class TriageReport:
    """Result of :func:`analyze_runs`.

    ``tests`` and ``skipped_only`` may be empty (all suites empty).

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` or a skipped test name is out of range.
    """

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_count(self.run_count, "run_count")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError("run_count is out of range")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, TestSummary) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of TestSummary")
        if not isinstance(self.skipped_only, tuple) or not all(
            isinstance(key, tuple) and len(key) == 2 for key in self.skipped_only
        ):
            raise TypeError("skipped_only must be a tuple of (classname, name)")
        for classname, name in self.skipped_only:
            _check_names(classname, name)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_time(value: str | None) -> Decimal | None:
    """Parse a ``time`` attribute, which may use thousands separators."""
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise ValueError("testcase has a malformed time attribute")
    duration = Decimal(text.replace(",", ""))
    _check_duration(duration)
    return duration


def _parse_case(element: ET.Element) -> TestCaseResult:
    """Convert one ``<testcase>`` element."""
    tags = [_local_name(child.tag) for child in element]
    reruns = sum(tag in ("rerunFailure", "rerunError") for tag in tags)
    flaky = sum(tag in ("flakyFailure", "flakyError") for tag in tags)
    attempts: tuple[bool, ...]
    if "failure" in tags or "error" in tags:
        attempts = (False,) * (1 + reruns + flaky)
    elif reruns:
        attempts = (False,) * (reruns + flaky)
    elif (
        "skipped" in tags
        or element.get("status") == "notrun"
        or element.get("result") in ("skipped", "suppressed")
    ):
        attempts = ()
    else:
        attempts = (False,) * flaky + (True,)
    return TestCaseResult(
        classname=element.get("classname", ""),
        name=element.get("name", ""),
        attempts=attempts,
        duration=_parse_time(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML document into results in document order.

    A document with empty suites yields an empty tuple; empty text is an error.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text is empty, too long, not well-formed, declares a
            DOCTYPE/ENTITY, has another root element, or has a testcase with an
            empty name or invalid time.  Document content is never echoed.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if len(xml_text) > MAX_XML_CHARS:
        raise ValueError("JUnit XML is too long")
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise ValueError("JUnit XML is empty")
    if any(match.group(1) for match in _MARKUP_RE.finditer(text)):
        raise ValueError(
            "DOCTYPE, ENTITY, other declarations and unterminated markup "
            "are not allowed"
        )
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeEncodeError):
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")
    return tuple(
        _parse_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _summarize(
    key: tuple[str, str], runs: list[list[TestCaseResult]]
) -> TestSummary | None:
    """Aggregate one test's entries per run; ``None`` if it was never executed."""
    attempts: list[bool] = []
    states: list[str] = []
    durations: list[Decimal] = []
    skipped_runs = 0
    for entries in runs:
        in_run = [attempt for entry in entries for attempt in entry.attempts]
        if not in_run:
            skipped_runs += 1
            continue
        attempts.extend(in_run)
        states.append("M" if len(set(in_run)) > 1 else "P" if in_run[0] else "F")
        durations.extend(
            entry.duration
            for entry in entries
            if entry.attempts and entry.duration is not None
        )
    if not attempts:
        return None

    history = "".join(states)
    if set(history) == {"P"}:
        classification = STABLE_PASS
    elif set(history) == {"F"}:
        classification = STABLE_FAIL
    elif re.fullmatch("P+F+", history):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flakiness = 0
    if classification == FLAKY:
        flakiness = sum(a != b for a, b in zip(attempts, attempts[1:]))
    durations.sort()
    p95 = None
    if durations:
        p95 = durations[(95 * len(durations) + 99) // 100 - 1]
    return TestSummary(
        classname=key[0],
        name=key[1],
        classification=classification,
        passes=attempts.count(True),
        failures=attempts.count(False),
        skipped_runs=skipped_runs,
        flakiness=flakiness,
        duration_p95=p95,
    )


def _rank(test: TestSummary) -> tuple[int, int, str, str]:
    """Sort key: most flaky, then most failures, then identity."""
    return (-test.flakiness, -test.failures, test.classname, test.name)


def analyze_runs(runs: list[str] | tuple[str, ...]) -> TriageReport:
    """Aggregate JUnit XML documents, one per CI run, ordered oldest first.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of strings.
        ValueError: if there are no runs or more than :data:`MAX_RUNS`, or a
            document is rejected by :func:`parse_junit_xml`.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple of str")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must contain 1 to {MAX_RUNS} documents")

    histories: dict[tuple[str, str], dict[int, list[TestCaseResult]]] = {}
    for index, xml_text in enumerate(runs):
        for case in parse_junit_xml(xml_text):
            history = histories.setdefault((case.classname, case.name), {})
            history.setdefault(index, []).append(case)

    tests: list[TestSummary] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in sorted(histories.items()):
        summary = _summarize(key, list(history.values()))
        if summary is None:
            skipped_only.append(key)
        else:
            tests.append(summary)
    return TriageReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank)),
        skipped_only=tuple(skipped_only),
    )


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration as plain decimal text without trailing zeros."""
    if value is None:
        return None
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def render_json(report: TriageReport) -> str:
    """Render a report as deterministic JSON ending in a newline.

    ``pass_rate`` and ``duration_p95`` are strings so that they stay exact.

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
                "flakiness": test.flakiness,
                "passes": test.passes,
                "failures": test.failures,
                "skipped_runs": test.skipped_runs,
                "pass_rate": _ratio(test.pass_rate),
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
    """Make untrusted text safe inside a Markdown table cell or list item."""
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", _CONTROL_RE.sub(" ", text))


def render_markdown(report: TriageReport) -> str:
    """Render a report as a deterministic Markdown triage table.

    A missing p95 is shown as ``-``.  Skipped-only tests are listed below the
    table when there are any.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    lines = [
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) | Skipped runs |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank), 1):
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.classification} | {test.flakiness} | {test.failures} "
            f"| {_ratio(test.pass_rate)} "
            f"| {_seconds(test.duration_p95) or '-'} | {test.skipped_runs} |"
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(
            f"- {_cell(classname)} :: {_cell(name)}"
            for classname, name in sorted(report.skipped_only)
        )
    return "\n".join(lines) + "\n"

"""Classify flaky tests from the JUnit XML reports of ordered CI runs.

:func:`parse_junit_xml` reads one report, :func:`classify_runs` aggregates one
report per CI run (oldest first), and :func:`render_json` and
:func:`render_markdown` emit the triage table.

Accepted format: a ``testsuites`` or ``testsuite`` root (any XML namespace),
arbitrarily nested suites, and ``testcase`` elements with a non-blank ``name``,
an optional ``classname`` and an optional ``time`` in seconds (plain, exponent
or comma-grouped such as ``1,234.5``).  A ``failure`` or ``error`` child means
failed, otherwise ``skipped`` means skipped, otherwise passed.  Surefire's
``flakyFailure``/``flakyError`` mark a pass that needed a retry.  Documents with
a DOCTYPE or ENTITY declaration are rejected before parsing.

A test is identified by ``(classname, name)``.  Repeated entries in one run are
merged: the run is failed if any entry failed, else passed if any passed, else
skipped; a run holding both a pass and a failure is flaky.  Skipped and absent
runs are ignored for classification:

- ``flaky``: a run needed a retry or was mixed, or outcomes changed in any way
  other than a single pass-to-fail step (a fail-to-pass recovery included);
- ``stable_pass`` / ``stable_fail``: every executed run passed / failed;
- ``newly_regressed``: one or more passes followed only by failures.

``flakiness`` is zero unless the test is flaky, in which case it is the share
of adjacent outcomes that differ (a retried or mixed run counts as a failure
followed by a pass).  ``duration_p95`` is the nearest-rank 95th percentile of
the times of all non-skipped entries, or ``None`` if none was timed.  Tests that
never executed are listed separately as ``skipped_only``.

Deliberate limits: input is decoded text (``str``), not bytes; suite-level
errors outside a ``testcase`` and suite summary attributes are ignored.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_STATUSES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.ASCII,
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|&~])")


def _check_names(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


def _check_count(value: object, label: str) -> None:
    """Validate a non-negative integer count."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


def _check_duration(value: object, label: str) -> None:
    """Validate an optional duration in seconds."""
    if value is None:
        return
    if not isinstance(value, float):
        raise TypeError(f"{label} must be a float or None")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and not negative")


def _identifier(classname: str, name: str) -> str:
    """Join a test identity for display."""
    return f"{classname}.{name}" if classname else name


@dataclass(frozen=True)
class CaseResult:
    """One ``testcase`` entry of a report.

    ``classname`` may be empty.  ``retried`` marks a pass that needed a rerun.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, ``status`` is unknown, ``retried``
            is set on a non-pass, or ``duration`` is negative or not finite.
    """

    classname: str
    name: str
    status: str
    retried: bool = False
    duration: float | None = None

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        if not isinstance(self.status, str) or not isinstance(self.retried, bool):
            raise TypeError("status must be a str and retried a bool")
        if self.status not in _STATUSES:
            raise ValueError("unknown status")
        if self.retried and self.status != PASSED:
            raise ValueError("only a passed case can be retried")
        _check_duration(self.duration, "duration")


@dataclass(frozen=True)
class TestTriage:
    """Aggregate of one executed test; counts are numbers of CI runs.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a value is out of range or contradicts
            ``classification``.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    duration_p95: float | None

    def __post_init__(self) -> None:
        _check_names(self.classname, self.name)
        for label in ("passed", "failed", "skipped"):
            _check_count(getattr(self, label), label)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        _check_duration(self.duration_p95, "duration_p95")
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        if self.passed + self.failed == 0:
            raise ValueError("a triaged test needs at least one executed run")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness must be between 0 and 1")
        if (self.classification == FLAKY) != (self.flakiness > 0):
            raise ValueError("flakiness must be positive exactly for flaky tests")
        if (
            (self.classification == STABLE_PASS and self.failed)
            or (self.classification == STABLE_FAIL and self.passed)
            or (
                self.classification == NEWLY_REGRESSED
                and not (self.passed and self.failed)
            )
        ):
            raise ValueError("classification contradicts the run counts")

    @property
    def identifier(self) -> str:
        """``classname.name``, or ``name`` when there is no class."""
        return _identifier(self.classname, self.name)

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.passed + self.failed)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`classify_runs`.

    ``tests`` and ``skipped_only`` (``(classname, name)`` pairs) may be empty,
    as happens when every suite is empty.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is below 1, a test is listed twice, or a
            test has more runs than ``run_count``.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_count(self.run_count, "run_count")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(
            self.skipped_only, tuple
        ):
            raise TypeError("tests and skipped_only must be tuples")
        keys: list[tuple[str, str]] = []
        for test in self.tests:
            if not isinstance(test, TestTriage):
                raise TypeError("tests must contain TestTriage items")
            if test.passed + test.failed + test.skipped > self.run_count:
                raise ValueError("a test has more runs than run_count")
            keys.append((test.classname, test.name))
        for key in self.skipped_only:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("skipped_only must contain (classname, name) pairs")
            _check_names(*key)
            keys.append(key)
        if len(set(keys)) != len(keys):
            raise ValueError("a test is listed more than once")


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _has_declaration(text: str) -> bool:
    """Whether the XML prolog holds a DOCTYPE or ENTITY declaration.

    Comments and processing instructions are skipped, so the same words inside
    them, or later inside CDATA, are not mistaken for declarations.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        for opening, closing in (("<!--", "-->"), ("<?", "?>")):
            if text.startswith(opening, position):
                end = text.find(closing, position + len(opening))
                if end < 0:
                    return False  # unterminated: the XML parser rejects it
                position = end + len(closing)
                break
        else:
            return text.startswith(("<!DOCTYPE", "<!ENTITY"), position)


def _parse_time(raw: str | None) -> float | None:
    """Convert a ``time`` attribute to seconds."""
    if raw is None:
        return None
    value = raw.strip()
    if not _TIME_RE.fullmatch(value):
        raise ValueError("testcase time is not a non-negative number")
    seconds = float(value.replace(",", ""))
    if not math.isfinite(seconds):
        raise ValueError("testcase time is out of range")
    return seconds


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``testcase`` element."""
    tags = {_local_name(child.tag) for child in element}
    retried = False
    if tags & {"failure", "error"}:
        status = FAILED
    elif "skipped" in tags:
        status = SKIPPED
    else:
        status = PASSED
        retried = bool(tags & {"flakyFailure", "flakyError"})
    return CaseResult(
        classname=element.get("classname", ""),
        name=element.get("name", ""),
        status=status,
        retried=retried,
        duration=_parse_time(element.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its cases, in document order.

    A suite without test cases yields an empty tuple; empty or blank text is
    not a report and is rejected.  One leading byte order mark is allowed.

    Raises:
        TypeError: if ``xml_text`` is not a str.
        ValueError: if the text is blank, declares a DOCTYPE or ENTITY, is not
            well-formed XML, has another root element, or has a test case with
            a blank name or invalid time.  Messages omit document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise ValueError("JUnit XML is empty")
    if _has_declaration(text):
        raise ValueError("DOCTYPE and ENTITY declarations are not supported")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _triage(
    key: tuple[str, str], history: list[list[CaseResult]]
) -> TestTriage | None:
    """Aggregate the per-run entries of one test; ``None`` if never executed."""
    counts = dict.fromkeys(_STATUSES, 0)
    outcomes: list[str] = []
    durations: list[float] = []
    unstable = False
    for entries in history:
        statuses = {entry.status for entry in entries}
        status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
        counts[status] += 1
        durations.extend(
            entry.duration
            for entry in entries
            if entry.status != SKIPPED and entry.duration is not None
        )
        if any(e.retried for e in entries) or {PASSED, FAILED} <= statuses:
            unstable = True
            outcomes += (FAILED, PASSED)
        elif status != SKIPPED:
            outcomes.append(status)
    if not outcomes:
        return None

    changes = sum(a != b for a, b in zip(outcomes, outcomes[1:]))
    flakiness = Fraction(0)
    if not unstable and changes == 0:
        classification = STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    elif not unstable and changes == 1 and outcomes[0] == PASSED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
        flakiness = Fraction(changes, len(outcomes) - 1)

    durations.sort()
    # Nearest rank, in integers: ceil(0.95 * n) - 1.
    p95 = durations[(95 * len(durations) + 99) // 100 - 1] if durations else None
    return TestTriage(
        classname=key[0],
        name=key[1],
        classification=classification,
        passed=counts[PASSED],
        failed=counts[FAILED],
        skipped=counts[SKIPPED],
        flakiness=flakiness,
        duration_p95=p95,
    )


def _ranked(tests: Sequence[TestTriage]) -> list[TestTriage]:
    """Order by flakiness, then failure count (both descending), then identity."""
    return sorted(
        tests, key=lambda t: (-t.flakiness, -t.failed, t.classname, t.name)
    )


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate one JUnit XML document per CI run, ordered oldest first.

    At least one run is required; runs with empty suites are allowed.  Tests in
    the result are ranked as in the rendered tables.

    Raises:
        TypeError: if ``runs`` is not a sequence of str (a lone str or bytes is
            not accepted).
        ValueError: if ``runs`` is empty or a report is rejected by
            :func:`parse_junit_xml`; the message gives the run index.
    """
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes, bytearray)):
        raise TypeError("runs must be a sequence of str")
    if not runs:
        raise ValueError("at least one run is required")

    histories: dict[tuple[str, str], list[list[CaseResult]]] = {}
    for index, xml_text in enumerate(runs):
        if not isinstance(xml_text, str):
            raise TypeError(f"run {index} must be a str")
        try:
            cases = parse_junit_xml(xml_text)
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        this_run: dict[tuple[str, str], list[CaseResult]] = {}
        for case in cases:
            this_run.setdefault((case.classname, case.name), []).append(case)
        for key, entries in this_run.items():
            histories.setdefault(key, []).append(entries)

    tests: list[TestTriage] = []
    skipped_only: list[tuple[str, str]] = []
    for key in sorted(histories):
        triage = _triage(key, histories[key])
        if triage is None:
            skipped_only.append(key)
        else:
            tests.append(triage)
    return FlakinessReport(len(runs), tuple(_ranked(tests)), tuple(skipped_only))


def render_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys and ranked tests.

    ``pass_rate`` and ``flakiness`` are exact fraction strings; ``pass_rate``
    is ``passed/executed``, unreduced.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": f"{test.passed}/{test.passed + test.failed}",
                "flakiness": str(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(_ranked(report.tests), start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make a test identifier safe for a Markdown table cell."""
    flat = " ".join(text.splitlines()).replace("\t", " ")
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", flat)


def render_markdown(report: FlakinessReport) -> str:
    """Render a report as a ranked Markdown triage table.

    A report without tests yields the header rows only.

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
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate "
        "| p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(_ranked(report.tests), start=1):
        p95 = "-" if test.duration_p95 is None else str(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {_cell(test.classification)} "
            f"| {test.flakiness} | {test.failed} "
            f"| {test.passed}/{test.passed + test.failed} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped in every run", ""]
        lines += [
            f"- {_cell(_identifier(*key))}" for key in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

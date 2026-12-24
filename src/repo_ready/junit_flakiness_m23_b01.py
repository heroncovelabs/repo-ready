"""Aggregate JUnit XML reports from ordered CI runs and rank flaky tests.

``aggregate_runs`` takes the XML text of each CI run, oldest first, and returns
a :class:`FlakinessReport`; ``render_json`` and ``render_markdown`` turn it
into triage tables ranked by flakiness (highest first), then failure count
(highest first), then identifier.

Per run, a test is ``passed``, ``failed`` (``<failure>`` or ``<error>``),
``skipped`` (``<skipped>`` or ``status="notrun"``) or ``flaky``: it has a
Surefire ``<flakyFailure>``/``<flakyError>`` child, or it occurs more than once
in the run and both passed and failed.  A run that does not contain the test
is recorded as ``None``.  Skipped and absent runs are ignored by every metric.

Classification, over the executed runs in order:

- ``stable_pass``: every run passed;
- ``stable_fail``: every run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other history, including a recovery (fail then pass);
- ``None``: the test was never executed, so it cannot be classified.

The pass rate is the exact fraction of executed runs that cleanly passed.  The
failure count is the number of runs that were ``failed`` or ``flaky``.  The
flakiness score is the share of adjacent executed outcomes that switch between
pass and fail, where a ``flaky`` run counts as a failure followed by a pass.
The duration p95 uses the nearest-rank method over the ``time`` attributes of
all non-skipped occurrences.

Deliberate limits:

- Reports must be ``str``; callers decode files themselves.
- Any DOCTYPE (and therefore any ENTITY declaration) is rejected.
- The root must be ``<testsuites>`` or ``<testsuite>`` and each ``<testcase>``
  must be a direct child of a ``<testsuite>``.  XML namespaces are ignored.
- A test is identified by ``classname.name`` (``name`` alone without a class),
  across all suites.
- ``time`` is non-negative seconds, optionally in exponent form (at most two
  exponent digits) or with ``,`` thousands separators, at most
  :data:`MAX_DURATION_CHARS` characters and :data:`MAX_DURATION_SECONDS`.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_DURATION_CHARS = 32

_STATUSES = (PASSED, FAILED, SKIPPED, FLAKY_RUN)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_DURATION_RE = re.compile(
    r"\+?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,2})?"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_MARKDOWN_RE = re.compile(r"([\\`*_\[\]|~])")


def _check_identifier(identifier: object) -> None:
    """Require a non-blank string identifier."""
    if not isinstance(identifier, str):
        raise TypeError("identifier must be a str")
    if not identifier.strip():
        raise ValueError("identifier must not be blank")


def _check_duration(duration: object) -> None:
    """Require a finite ``Decimal`` within the supported range."""
    if not isinstance(duration, Decimal):
        raise TypeError("duration must be a Decimal")
    if not duration.is_finite() or not 0 <= duration <= MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` occurrence.

    ``duration`` is ``None`` when the element has no ``time`` attribute.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the identifier is blank, the status is unknown or the
            duration is out of range.
    """

    identifier: str
    status: str
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identifier(self.identifier)
        if not isinstance(self.status, str):
            raise TypeError("status must be a str")
        if self.status not in _STATUSES:
            raise ValueError("unknown status")
        if self.duration is not None:
            _check_duration(self.duration)


@dataclass(frozen=True)
class TestHistory:
    """The history of one test across all runs.

    ``outcomes`` holds one status (or ``None`` when absent) per run, oldest
    first.  ``durations`` may be empty when no timing was reported.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if the identifier is blank, ``outcomes`` is empty, holds
            an unknown status or only ``None``, a duration is out of range,
            or durations are given for a test that never executed.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    outcomes: tuple[str | None, ...]
    durations: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        _check_identifier(self.identifier)
        if not isinstance(self.outcomes, tuple):
            raise TypeError("outcomes must be a tuple")
        if not isinstance(self.durations, tuple):
            raise TypeError("durations must be a tuple")
        for outcome in self.outcomes:
            if outcome is not None and not isinstance(outcome, str):
                raise TypeError("each outcome must be a str or None")
            if outcome is not None and outcome not in _STATUSES:
                raise ValueError("unknown outcome")
        if all(outcome is None for outcome in self.outcomes):
            raise ValueError("outcomes must record the test in at least one run")
        for duration in self.durations:
            _check_duration(duration)
        if self.durations and not self._executed:
            raise ValueError("a never-executed test cannot have durations")

    @property
    def _executed(self) -> tuple[str, ...]:
        return tuple(o for o in self.outcomes if o not in (None, SKIPPED))

    @property
    def passes(self) -> int:
        """Number of runs that cleanly passed."""
        return self.outcomes.count(PASSED)

    @property
    def failures(self) -> int:
        """Number of runs with at least one failure."""
        return self.outcomes.count(FAILED) + self.outcomes.count(FLAKY_RUN)

    @property
    def skips(self) -> int:
        """Number of runs that skipped the test."""
        return self.outcomes.count(SKIPPED)

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed runs that passed; ``None`` if never run."""
        executed = self._executed
        return Fraction(self.passes, len(executed)) if executed else None

    @property
    def flakiness(self) -> Fraction:
        """Share of adjacent executed outcomes that switch pass/fail."""
        sequence: list[str] = []
        for outcome in self._executed:
            sequence.extend(
                (FAILED, PASSED) if outcome == FLAKY_RUN else (outcome,)
            )
        if len(sequence) < 2:
            return Fraction(0)
        switches = sum(a != b for a, b in zip(sequence, sequence[1:]))
        return Fraction(switches, len(sequence) - 1)

    @property
    def classification(self) -> str | None:
        """The triage class, or ``None`` if the test never executed."""
        executed = self._executed
        if not executed:
            return None
        if FLAKY_RUN in executed:
            return FLAKY
        if FAILED not in executed:
            return STABLE_PASS
        if PASSED not in executed:
            return STABLE_FAIL
        first_failure = executed.index(FAILED)
        if PASSED not in executed[first_failure:]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration; ``None`` without timings."""
        if not self.durations:
            return None
        rank = (95 * len(self.durations) + 99) // 100
        return sorted(self.durations)[rank - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated histories; ``tests`` may be empty (all suites were empty).

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is below 1, identifiers repeat or a
            history does not have ``run_count`` outcomes.
    """

    run_count: int
    tests: tuple[TestHistory, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple):
            raise TypeError("tests must be a tuple")
        seen: set[str] = set()
        for test in self.tests:
            if not isinstance(test, TestHistory):
                raise TypeError("each test must be a TestHistory")
            if len(test.outcomes) != self.run_count:
                raise ValueError("each history needs one outcome per run")
            if test.identifier in seen:
                raise ValueError("test identifiers must be unique")
            seen.add(test.identifier)

    @property
    def ranked(self) -> tuple[TestHistory, ...]:
        """Tests ordered by flakiness, failure count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flakiness, -t.failures, t.identifier),
            )
        )


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that fails if the parser itself meets a DOCTYPE."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY is not supported")


def _has_dtd(text: str) -> bool:
    """Whether the XML prolog contains a DOCTYPE or ENTITY declaration."""
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        for opening, closing in (("<?", "?>"), ("<!--", "-->")):
            if text.startswith(opening, position):
                end = text.find(closing, position + len(opening))
                if end < 0:  # unterminated: left for the parser to reject
                    return False
                position = end + len(closing)
                break
        else:
            return text.startswith(("<!DOCTYPE", "<!ENTITY"), position)


def _parse_duration(value: str | None) -> Decimal | None:
    """Convert a ``time`` attribute, or raise ``ValueError``."""
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_DURATION_CHARS or not _DURATION_RE.fullmatch(text):
        raise ValueError("testcase has a malformed time attribute")
    duration = Decimal(text.replace(",", ""))
    _check_duration(duration)
    return duration


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (element.get("name") or "").strip()
    if not name:
        raise ValueError("testcase is missing a name")
    classname = (element.get("classname") or "").strip()
    children = {_local_name(child.tag) for child in element}
    if children & {"failure", "error"}:
        status = FAILED
    elif children & {"flakyFailure", "flakyError"}:
        status = FLAKY_RUN
    elif "skipped" in children or element.get("status") == "notrun":
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=f"{classname}.{name}" if classname else name,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    A well-formed report with empty suites yields ``()``; blank text is not a
    report and is rejected.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        ValueError: if the text is blank, declares a DOCTYPE/ENTITY, is not
            well-formed, is not JUnit-shaped, or has a test case without a
            name or with a bad ``time``.  Messages omit document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.removeprefix(_BOM)
    if not text.strip():
        raise ValueError("JUnit XML is empty")
    # The parser would silently skip a further BOM, hiding what follows it
    # from the prolog check.
    if text.startswith(_BOM):
        raise ValueError("malformed JUnit XML: repeated byte-order mark")
    if _has_dtd(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY is not supported")
    try:
        parser = ET.XMLParser(target=_NoDoctypeBuilder())
        root = ET.fromstring(text, parser=parser)
    except (ET.ParseError, UnicodeError):
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")

    cases: list[CaseResult] = []
    for parent in root.iter():
        for child in parent:
            if _local_name(child.tag) != "testcase":
                continue
            if _local_name(parent.tag) != "testsuite":
                raise ValueError("testcase must be inside a testsuite")
            cases.append(_case_result(child))
    return tuple(cases)


def _merge_statuses(statuses: set[str]) -> str:
    """Combine every occurrence of a test within one run."""
    if FLAKY_RUN in statuses or {PASSED, FAILED} <= statuses:
        return FLAKY_RUN
    if FAILED in statuses:
        return FAILED
    return PASSED if PASSED in statuses else SKIPPED


def aggregate_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports, one per CI run, ordered oldest first.

    Runs with empty suites are allowed and count as runs in which every test
    is absent.

    Raises:
        TypeError: if ``xml_runs`` is not a sequence (a single string is not
            accepted) or an item is not a ``str``.
        ValueError: if ``xml_runs`` is empty or a report is invalid (see
            :func:`parse_junit_run`); the message names the run index.
    """
    if not isinstance(xml_runs, Sequence) or isinstance(
        xml_runs, (str, bytes, bytearray)
    ):
        raise TypeError("xml_runs must be a sequence of str")
    if not xml_runs:
        raise ValueError("xml_runs must not be empty")

    runs: list[dict[str, set[str]]] = []
    durations: dict[str, list[Decimal]] = {}
    for index, xml_text in enumerate(xml_runs):
        try:
            cases = parse_junit_run(xml_text)
        except TypeError:
            raise TypeError(f"run {index}: report must be a str") from None
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        statuses: dict[str, set[str]] = {}
        for case in cases:
            statuses.setdefault(case.identifier, set()).add(case.status)
            samples = durations.setdefault(case.identifier, [])
            if case.status != SKIPPED and case.duration is not None:
                samples.append(case.duration)
        runs.append(statuses)

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(
            TestHistory(
                identifier=identifier,
                outcomes=tuple(
                    _merge_statuses(run[identifier]) if identifier in run else None
                    for run in runs
                ),
                durations=tuple(durations[identifier]),
            )
            for identifier in sorted(durations)
        ),
    )


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _decimal_text(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def render_json(report: FlakinessReport) -> str:
    """Render the ranked triage table as deterministic JSON.

    Pass rate and flakiness are exact ``"n/d"`` strings, p95 is a decimal
    string in seconds, and unavailable values are ``null``.  A report without
    tests yields an empty ``tests`` list.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "test": test.identifier,
                "classification": test.classification,
                "flakiness": _fraction_text(test.flakiness),
                "failures": test.failures,
                "passes": test.passes,
                "skips": test.skips,
                "pass_rate": _fraction_text(test.pass_rate),
                "duration_p95": _decimal_text(test.duration_p95),
                "outcomes": list(test.outcomes),
            }
            for test in report.ranked
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Make a test identifier safe inside a Markdown table cell."""
    text = _CONTROL_RE.sub(" ", text)
    text = _MARKDOWN_RE.sub(r"\\\1", text.replace("&", "&amp;"))
    return text.replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown.

    Unavailable values show as ``-``.  A report without tests yields only the
    table header.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate "
        "| p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.ranked, start=1):
        cells = (
            str(rank),
            _markdown_cell(test.identifier),
            test.classification or "-",
            _fraction_text(test.flakiness),
            str(test.failures),
            _fraction_text(test.pass_rate) or "-",
            _decimal_text(test.duration_p95) or "-",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"

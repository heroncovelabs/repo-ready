"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Input is one JUnit XML document per CI run, oldest run first.  The root must be
``<testsuites>`` or ``<testsuite>`` (any namespace).  Any DOCTYPE, and therefore
any ENTITY declaration, is rejected.  A test is identified by the exact pair
``(classname, name)``; ``classname`` may be absent.

Each ``<testcase>`` gives one or more attempts.  ``<failure>`` or ``<error>``
means failed; otherwise ``<skipped>``, ``status="notrun"`` or
``result="skipped"/"suppressed"`` means skipped; otherwise passed.  Surefire
``<flakyFailure>``/``<flakyError>`` add failed attempts before the final one and
``<rerunFailure>``/``<rerunError>`` add failed attempts after it.  Repeated
``<testcase>`` elements in one run are further attempts, in document order.

Classification ignores skipped attempts and runs where a test is absent:

- ``stable_pass``: every attempt passed;
- ``stable_fail``: every attempt failed;
- ``newly_regressed``: passes followed only by failures, and no single run
  holds both a pass and a failure;
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped get no class and are listed separately.
The pass rate is passed/(passed+failed) attempts.  Duration p95 is the
nearest-rank percentile of the ``time`` values of non-skipped ``<testcase>``
elements.  Flakiness is, for flaky tests, the share of adjacent attempts whose
outcome changed, and zero otherwise.  Tests are ranked by flakiness, then
failure count (both descending), then classname and name.

Deliberate limits: ``time`` is an unsigned decimal, optionally with comma
thousands grouping or an exponent, of at most :data:`MAX_DURATION_CHARS`
characters, :data:`MAX_DURATION_PLACES` decimal places and a value of at most
:data:`MAX_DURATION_SECONDS`.  Suite-level counters are not read.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_CHARS = 32
MAX_DURATION_PLACES = 128
MAX_DURATION_SECONDS = Decimal("1000000000")

_STATUSES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_DURATION_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_MARKDOWN_SPECIALS = frozenset("\\`*_[]<>|&~")


class JUnitParseError(ValueError):
    """A JUnit XML document is empty, unsafe, malformed or out of range."""


def _check_identity(classname: object, name: object) -> None:
    """Validate a test's ``classname`` and ``name``."""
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
    if not value.is_finite() or value.is_signed() or value > MAX_DURATION_SECONDS:
        raise ValueError("duration is out of range")
    if value.as_tuple().exponent < -MAX_DURATION_PLACES:
        raise ValueError("duration has too many decimal places")


def _check_count(value: object, label: str) -> None:
    """Validate a non-negative integer."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


@dataclass(frozen=True)
class CaseResult:
    """One parsed ``<testcase>``; ``classname`` may be empty.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, ``attempts`` is empty or holds an
            unknown status, or the duration is out of range.
    """

    classname: str
    name: str
    attempts: tuple[str, ...]
    duration: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.attempts, tuple):
            raise TypeError("attempts must be a tuple")
        if not self.attempts or any(a not in _STATUSES for a in self.attempts):
            raise ValueError("attempts must be non-empty known statuses")
        _check_duration(self.duration)


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test that was executed at least once.

    Counts are attempts; ``transitions`` counts changes between adjacent
    non-skipped attempts.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a value is out of range or contradicts the others.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        for label in ("passed", "failed", "skipped", "transitions"):
            _check_count(getattr(self, label), label)
        _check_duration(self.duration_p95)
        mixed = self.passed > 0 and self.failed > 0
        most = min(self.passed + self.failed - 1, 2 * min(self.passed, self.failed))
        consistent = {
            STABLE_PASS: self.passed > 0 and self.failed == 0,
            STABLE_FAIL: self.failed > 0 and self.passed == 0,
            FLAKY: mixed,
            NEWLY_REGRESSED: mixed and self.transitions == 1,
        }[self.classification]
        least = 1 if mixed else 0
        if not consistent or not least <= self.transitions <= most:
            raise ValueError("classification and counts are inconsistent")

    @property
    def test_id(self) -> str:
        """``classname.name``, or just ``name`` without a class."""
        return f"{self.classname}.{self.name}" if self.classname else self.name

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of non-skipped attempts that passed."""
        return Fraction(self.passed, self.passed + self.failed)

    @property
    def flakiness(self) -> Fraction:
        """Exact outcome-change share for flaky tests, otherwise zero."""
        if self.classification != FLAKY:
            return Fraction(0)
        return Fraction(self.transitions, self.passed + self.failed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`classify_runs`.

    ``tests`` holds executed tests and ``skipped_only`` the
    ``(classname, name)`` pairs never executed.  Both may be empty, as when
    every suite is empty.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is below one, a name is blank or a test
            appears twice.
    """

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_count(self.run_count, "run_count")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(
            self.skipped_only, tuple
        ):
            raise TypeError("tests and skipped_only must be tuples")
        if not all(isinstance(test, TestHistory) for test in self.tests):
            raise TypeError("tests must hold TestHistory items")
        for key in self.skipped_only:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("skipped_only must hold (classname, name) tuples")
            _check_identity(*key)
        keys = [(t.classname, t.name) for t in self.tests] + list(self.skipped_only)
        if len(keys) != len(set(keys)):
            raise ValueError("a test appears more than once")


class _SafeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses document type declarations in any encoding."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(text: str | None) -> Decimal | None:
    """Parse a ``time`` attribute; ``None`` means the attribute is absent."""
    if text is None:
        return None
    value = text.strip()
    if len(value) > MAX_DURATION_CHARS or not _DURATION_RE.fullmatch(value):
        raise JUnitParseError("invalid testcase time")
    try:
        # Exponents beyond what ``decimal`` represents raise ArithmeticError.
        duration = Decimal(value.replace(",", ""))
        _check_duration(duration)
    except (ArithmeticError, ValueError) as exc:
        raise JUnitParseError(f"invalid testcase time: {exc}") from None
    return duration


def _parse_case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name") or ""
    if not name.strip():
        raise JUnitParseError("testcase without a name")
    tags = [_local_name(child.tag) for child in element]
    if "failure" in tags or "error" in tags:
        final = FAILED
    elif (
        "skipped" in tags
        or element.get("status") == "notrun"
        or element.get("result") in ("skipped", "suppressed")
    ):
        final = SKIPPED
    else:
        final = PASSED
    before = sum(tag in ("flakyFailure", "flakyError") for tag in tags)
    after = sum(tag in ("rerunFailure", "rerunError") for tag in tags)
    return CaseResult(
        classname=element.get("classname") or "",
        name=name,
        attempts=(FAILED,) * before + (final,) + (FAILED,) * after,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_xml(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into cases in document order.

    ``bytes`` are decoded as the XML declaration or BOM says.  An empty suite
    yields an empty tuple; an empty document is an error.

    Raises:
        TypeError: if ``xml_text`` is not ``str`` or ``bytes``.
        JUnitParseError: if the document is empty, declares a DOCTYPE, is not
            well-formed, has another root, or holds a testcase with a blank
            name or invalid time.  Messages never include document content.
    """
    if not isinstance(xml_text, (str, bytes)):
        raise TypeError("xml_text must be str or bytes")
    if isinstance(xml_text, str):
        xml_text = xml_text.removeprefix(_BOM)
    if not xml_text.strip():
        raise JUnitParseError("empty JUnit XML document")
    parser = ET.XMLParser(target=_SafeTreeBuilder())
    try:
        parser.feed(xml_text)
        root = parser.close()
    except JUnitParseError:
        raise
    except (ET.ParseError, LookupError, ValueError):
        raise JUnitParseError("malformed JUnit XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    return tuple(
        _parse_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _history(
    key: tuple[str, str], runs: list[list[str]], durations: list[Decimal]
) -> TestHistory:
    """Classify one executed test from its per-run attempts."""
    attempts = [status for run in runs for status in run]
    executed = [status for status in attempts if status != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    transitions = sum(a != b for a, b in zip(executed, executed[1:]))
    mixed_run = any(PASSED in run and FAILED in run for run in runs)
    if not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif transitions == 1 and executed[0] == PASSED and not mixed_run:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    p95 = None
    if durations:
        rank = (95 * len(durations) + 99) // 100  # ceil without floats
        p95 = sorted(durations)[rank - 1]
    return TestHistory(
        classname=key[0],
        name=key[1],
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(attempts) - len(executed),
        transitions=transitions,
        duration_p95=p95,
    )


def _rank_key(test: TestHistory) -> tuple[Fraction, int, str, str]:
    """Sort key: flakiness, then failures, then identity."""
    return (-test.flakiness, -test.failed, test.classname, test.name)


def classify_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents, ordered oldest first, into a report.

    At least one run is required; a run may contain only empty suites.

    Raises:
        TypeError: if ``runs`` is not a non-string sequence, or an item is not
            ``str`` or ``bytes``.
        ValueError: if ``runs`` is empty.
        JUnitParseError: if a document is rejected by :func:`parse_junit_xml`.
    """
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes, bytearray)):
        raise TypeError("runs must be a sequence of XML documents")
    if not runs:
        raise ValueError("runs must not be empty")
    attempts: dict[tuple[str, str], list[list[str]]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for document in runs:
        current: dict[tuple[str, str], list[str]] = {}
        for case in parse_junit_xml(document):
            key = (case.classname, case.name)
            current.setdefault(key, []).extend(case.attempts)
            times = durations.setdefault(key, [])
            if case.duration is not None and set(case.attempts) != {SKIPPED}:
                times.append(case.duration)
        for key, statuses in current.items():
            attempts.setdefault(key, []).append(statuses)

    tests: list[TestHistory] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in attempts.items():
        if all(status == SKIPPED for run in history for status in run):
            skipped_only.append(key)
        else:
            tests.append(_history(key, history, durations[key]))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _ratio(value: Fraction) -> str:
    """Format an exact ratio as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration exactly, without exponent or trailing zeros."""
    if value is None:
        return None
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: FlakinessReport) -> str:
    """Render a report as deterministic JSON ending in a newline.

    Ratios and durations are strings so that they stay exact.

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
                "test_id": t.test_id,
                "classname": t.classname,
                "name": t.name,
                "classification": t.classification,
                "flakiness": _ratio(t.flakiness),
                "pass_rate": _ratio(t.pass_rate),
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "duration_p95": _seconds(t.duration_p95),
            }
            for rank, t in enumerate(sorted(report.tests, key=_rank_key), start=1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape text so it stays literal inside one Markdown table cell."""
    parts = []
    for char in text:
        if not char.isprintable():
            char = char.encode("unicode_escape").decode("ascii")
        parts.append("".join("\\" + c if c in _MARKDOWN_SPECIALS else c for c in char))
    return "".join(parts)


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown ending in a newline.

    Skipped-only tests follow in a list.  A report without tests gives a table
    with no rows.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Class | Flakiness | Failed | Passed | Skipped "
        "| Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(sorted(report.tests, key=_rank_key), start=1):
        p95 = _seconds(t.duration_p95)
        lines.append(
            f"| {rank} | {_cell(t.test_id)} | {t.classification} "
            f"| {_ratio(t.flakiness)} | {t.failed} | {t.passed} | {t.skipped} "
            f"| {_ratio(t.pass_rate)} | {'-' if p95 is None else p95} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [
            f"- {_cell(f'{classname}.{name}' if classname else name)}"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

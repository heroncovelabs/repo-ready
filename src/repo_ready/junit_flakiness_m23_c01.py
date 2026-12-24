"""Multi-run JUnit XML parsing and deterministic flaky-test triage.

Typical use: build one :class:`CiRun` per CI run with :func:`parse_run`, pass
them oldest first to :func:`aggregate_runs`, then render the result with
:func:`to_json` or :func:`to_markdown`.

Parsing
    Documents are ``str`` or ``bytes`` (any encoding expat understands) with a
    ``<testsuites>`` or ``<testsuite>`` root; suites may be nested and XML
    namespaces are ignored.  Any DOCTYPE (and therefore any ENTITY
    declaration) is rejected.  A case with ``<failure>`` or ``<error>`` is
    failed; otherwise one with ``<skipped>`` or ``status="notrun"`` is skipped;
    any other case passed.  ``time`` is optional.

Identity and classification
    A test is identified by ``(classname, name)``.  Repeated cases within one
    run are all counted, in document order, as retries.  Skipped results are
    ignored when classifying:

    * ``stable_pass``: every executed result passed;
    * ``stable_fail``: every executed result failed;
    * ``newly_regressed``: passes followed only by failures, with no single run
      holding both outcomes;
    * ``flaky``: any other mix, including a failure that was later fixed.

    Tests that were only ever skipped get no classification and are listed
    separately.  *Flakiness* is the share of adjacent executed results that
    differ, for ``flaky`` tests, and zero for every other test.  The pass rate
    is passes over executed results; p95 is the nearest-rank 95th percentile of
    the durations of executed results.

Deliberate limits
    Surefire ``flakyFailure``/``rerunFailure``-style children are ignored, so
    only the case's final outcome counts.  ``time`` is at most
    :data:`MAX_DURATION_CHARS` characters, optionally with ``,`` thousands
    separators or an exponent of at most two digits, and lies between 0 and
    :data:`MAX_DURATION_SECONDS` seconds.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_DURATION_CHARS = 32
MAX_DURATION_DECIMAL_PLACES = 150

_STATUSES = (PASSED, FAILED, SKIPPED)
_SUITE_TAGS = frozenset({"testsuite", "testsuites"})
_DURATION_RE = re.compile(
    r"\+?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,2})?"
)
_MARKDOWN_SPECIAL = frozenset("\\`*_[]<>|&#~")


class JunitXmlError(ValueError):
    """A document is empty, malformed or not a valid JUnit report."""


class UnsafeXmlError(JunitXmlError):
    """A document carries a DOCTYPE or ENTITY declaration."""


def _require_type(value: object, expected: type, label: str) -> None:
    """Raise ``TypeError`` unless ``value`` is an instance of ``expected``."""
    if not isinstance(value, expected):
        raise TypeError(
            f"{label} must be {expected.__name__}, not {type(value).__name__}"
        )


def _require_items(value: object, expected: type, label: str) -> None:
    """Require a tuple whose items are all instances of ``expected``."""
    _require_type(value, tuple, label)
    for item in value:
        _require_type(item, expected, f"{label} item")


def _require_run_id(run_id: object) -> None:
    """Require a non-blank, printable run identifier."""
    _require_type(run_id, str, "run_id")
    if not run_id.strip() or not run_id.isprintable():
        raise ValueError("run_id must be non-blank printable text")


@dataclass(frozen=True)
class TestResult:
    """One ``<testcase>`` outcome.

    ``classname`` may be empty; ``name`` must not be blank.  ``duration`` is in
    seconds, or ``None`` when the report gave no time.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is blank, unknown or out of range.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    status: str
    duration: Decimal | None = None

    def __post_init__(self) -> None:
        _require_type(self.classname, str, "classname")
        _require_type(self.name, str, "name")
        _require_type(self.status, str, "status")
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if self.status not in _STATUSES:
            raise ValueError(f"status must be one of {', '.join(_STATUSES)}")
        if self.duration is None:
            return
        _require_type(self.duration, Decimal, "duration")
        if (
            not self.duration.is_finite()
            or self.duration.is_signed()
            or self.duration > MAX_DURATION_SECONDS
            or self.duration.as_tuple().exponent < -MAX_DURATION_DECIMAL_PLACES
        ):
            raise ValueError("duration is out of range")


@dataclass(frozen=True)
class CiRun:
    """The results of one CI run; ``results`` may be empty (empty suites).

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_id`` is blank or not printable.
    """

    run_id: str
    results: tuple[TestResult, ...]

    def __post_init__(self) -> None:
        _require_run_id(self.run_id)
        _require_items(self.results, TestResult, "results")


@dataclass(frozen=True)
class TestTriage:
    """The history of one test: its results grouped by run, oldest first.

    Runs in which the test did not appear are left out.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the history is empty, has an empty run, or holds a
            result belonging to a different test.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    history: tuple[tuple[TestResult, ...], ...]

    def __post_init__(self) -> None:
        _require_type(self.classname, str, "classname")
        _require_type(self.name, str, "name")
        _require_items(self.history, tuple, "history")
        if not self.history or not all(self.history):
            raise ValueError("history and each of its runs must not be empty")
        for run in self.history:
            _require_items(run, TestResult, "history run")
            for result in run:
                if (result.classname, result.name) != (self.classname, self.name):
                    raise ValueError("history holds a result of a different test")

    def _executed(self) -> list[TestResult]:
        return [r for run in self.history for r in run if r.status != SKIPPED]

    def _count(self, status: str) -> int:
        return sum(r.status == status for run in self.history for r in run)

    @property
    def passes(self) -> int:
        """Number of passed results."""
        return self._count(PASSED)

    @property
    def failures(self) -> int:
        """Number of failed results."""
        return self._count(FAILED)

    @property
    def skips(self) -> int:
        """Number of skipped results."""
        return self._count(SKIPPED)

    @property
    def classification(self) -> str | None:
        """The category, or ``None`` if the test was never executed."""
        statuses = [r.status for r in self._executed()]
        if not statuses:
            return None
        if FAILED not in statuses:
            return STABLE_PASS
        if PASSED not in statuses:
            return STABLE_FAIL
        first_failure = statuses.index(FAILED)
        mixed_run = any(
            {PASSED, FAILED} <= {r.status for r in run} for run in self.history
        )
        if not mixed_run and PASSED not in statuses[first_failure:]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> Fraction:
        """Exact flip rate of a flaky test; zero for any other test."""
        if self.classification != FLAKY:
            return Fraction(0)
        statuses = [r.status for r in self._executed()]
        flips = sum(a != b for a, b in zip(statuses, statuses[1:]))
        return Fraction(flips, len(statuses) - 1)

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact passes over executed results, or ``None`` if never executed."""
        executed = self.passes + self.failures
        return Fraction(self.passes, executed) if executed else None

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank p95 of executed durations, or ``None`` if there are none."""
        durations = sorted(
            r.duration for r in self._executed() if r.duration is not None
        )
        if not durations:
            return None
        return durations[(95 * len(durations) + 99) // 100 - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """Aggregated triage over ordered runs; ``tests`` may be empty.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_ids`` is empty, invalid or repeated, or if a test
            appears twice.
    """

    run_ids: tuple[str, ...]
    tests: tuple[TestTriage, ...]

    def __post_init__(self) -> None:
        _require_type(self.run_ids, tuple, "run_ids")
        for run_id in self.run_ids:
            _require_run_id(run_id)
        _require_items(self.tests, TestTriage, "tests")
        if not self.run_ids:
            raise ValueError("at least one run is required")
        if len(set(self.run_ids)) != len(self.run_ids):
            raise ValueError("run_id values must be unique")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("tests must be unique")

    @property
    def ranked(self) -> tuple[TestTriage, ...]:
        """Executed tests by flakiness, then failures (both descending), then id."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is not None),
                key=lambda t: (-t.flakiness, -t.failures, t.classname, t.name),
            )
        )

    @property
    def unexecuted(self) -> tuple[TestTriage, ...]:
        """Tests that were only ever skipped, sorted by identity."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is None),
                key=lambda t: (t.classname, t.name),
            )
        )


def _reject_declaration(*_args: object) -> None:
    raise UnsafeXmlError("DOCTYPE and ENTITY declarations are not allowed")


def _load_root(document: str | bytes) -> ET.Element:
    """Safely parse ``document``, rejecting declarations before building a tree."""
    checker = expat.ParserCreate()
    checker.StartDoctypeDeclHandler = _reject_declaration
    checker.EntityDeclHandler = _reject_declaration
    try:
        checker.Parse(document, True)
        return ET.fromstring(document)
    except UnsafeXmlError:
        raise
    except (expat.ExpatError, ET.ParseError, LookupError, ValueError):
        # The original message may quote document content, so it is dropped.
        raise JunitXmlError("malformed or unsupported XML") from None


def _local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _parse_duration(text: str | None) -> Decimal | None:
    if text is None:
        return None
    value = text.strip()
    if len(value) > MAX_DURATION_CHARS or not _DURATION_RE.fullmatch(value):
        raise JunitXmlError("testcase time is not a valid non-negative number")
    duration = Decimal(value.replace(",", ""))
    if duration > MAX_DURATION_SECONDS:
        raise JunitXmlError("testcase time is out of range")
    return duration


def _parse_case(element: ET.Element) -> TestResult:
    name = element.get("name", "")
    if not name.strip():
        raise JunitXmlError("testcase without a name")
    children = {_local_name(child) for child in element}
    if children & {"failure", "error"}:
        status = FAILED
    elif "skipped" in children or element.get("status") == "notrun":
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(
        element.get("classname", ""),
        name,
        status,
        _parse_duration(element.get("time")),
    )


def parse_junit_xml(document: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML document into results in document order.

    A suite without test cases yields an empty tuple; an empty document is an
    error.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        UnsafeXmlError: if it declares a DOCTYPE or ENTITY.
        JunitXmlError: if it is empty, malformed, has another root element, or
            has a test case with a blank name or invalid time.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if not document.strip():
        raise JunitXmlError("document is empty")
    root = _load_root(document)
    if _local_name(root) not in _SUITE_TAGS:
        raise JunitXmlError("root element must be testsuite or testsuites")

    results: list[TestResult] = []
    pending = [root]
    while pending:
        element = pending.pop()
        tag = _local_name(element)
        if tag == "testcase":
            results.append(_parse_case(element))
        elif tag in _SUITE_TAGS:
            pending.extend(reversed(element))
    return tuple(results)


def parse_run(run_id: str, documents: Sequence[str | bytes]) -> CiRun:
    """Parse all reports of one CI run, keeping document order.

    Raises:
        TypeError: if ``run_id`` is not a string, ``documents`` is not a
            non-string sequence, or a document has the wrong type.
        ValueError: if ``run_id`` is blank or not printable, or ``documents``
            is empty.
        JunitXmlError: as for :func:`parse_junit_xml`.
    """
    _require_run_id(run_id)
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise TypeError("documents must be a sequence of str or bytes")
    if not documents:
        raise ValueError("documents must not be empty")
    return CiRun(
        run_id,
        tuple(r for document in documents for r in parse_junit_xml(document)),
    )


def aggregate_runs(runs: Sequence[CiRun]) -> FlakinessReport:
    """Aggregate runs, given oldest first, into a :class:`FlakinessReport`.

    Raises:
        TypeError: if ``runs`` is not a sequence of :class:`CiRun`.
        ValueError: if ``runs`` is empty or a ``run_id`` is repeated.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of CiRun")
    ordered = tuple(runs)
    _require_items(ordered, CiRun, "runs")

    histories: dict[tuple[str, str], list[tuple[TestResult, ...]]] = {}
    for run in ordered:
        grouped: dict[tuple[str, str], list[TestResult]] = {}
        for result in run.results:
            grouped.setdefault((result.classname, result.name), []).append(result)
        for key, results in grouped.items():
            histories.setdefault(key, []).append(tuple(results))

    return FlakinessReport(
        run_ids=tuple(run.run_id for run in ordered),
        tests=tuple(
            TestTriage(classname, name, tuple(history))
            for (classname, name), history in sorted(histories.items())
        ),
    )


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _duration_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _row(test: TestTriage) -> dict[str, object]:
    return {
        "classname": test.classname,
        "name": test.name,
        "classification": test.classification,
        "flakiness": _fraction_text(test.flakiness),
        "failures": test.failures,
        "passes": test.passes,
        "skips": test.skips,
        "pass_rate": _fraction_text(test.pass_rate),
        "duration_p95_seconds": _duration_text(test.duration_p95),
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and a trailing newline.

    ``tests`` is in rank order; fractions are ``"n/d"`` strings and durations
    are decimal strings, so no precision is lost.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    _require_type(report, FlakinessReport, "report")
    payload = {
        "run_ids": list(report.run_ids),
        "tests": [_row(test) for test in report.ranked],
        "unexecuted": [
            {"classname": t.classname, "name": t.name, "skips": t.skips}
            for t in report.unexecuted
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(value: object) -> str:
    """Escape a value so it cannot break or restyle a Markdown table."""
    if value is None:
        return "n/a"
    return "".join(
        "\\" + char
        if char in _MARKDOWN_SPECIAL
        else char
        if char.isprintable()
        else f"\\\\u{ord(char):04x}"
        for char in str(value)
    )


def to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table (and any skipped-only tests) as Markdown.

    Missing values show as ``n/a``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    _require_type(report, FlakinessReport, "report")
    lines = [
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Passes | Skips | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(report.ranked, start=1):
        row = _row(test)
        cells = [
            str(rank),
            _cell(row["classname"]),
            _cell(row["name"]),
            str(row["classification"]),
        ]
        cells += [
            _cell(row[key])
            for key in (
                "flakiness",
                "failures",
                "passes",
                "skips",
                "pass_rate",
                "duration_p95_seconds",
            )
        ]
        lines.append(f"| {' | '.join(cells)} |")
    if report.unexecuted:
        lines += ["", "| Skipped-only class | Test | Skips |", "| --- | --- | --- |"]
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} | {t.skips} |"
            for t in report.unexecuted
        ]
    return "\n".join(lines) + "\n"

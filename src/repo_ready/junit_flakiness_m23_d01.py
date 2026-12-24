"""Aggregate JUnit XML reports from ordered CI runs and triage flaky tests.

Each document is one CI run; documents are given oldest first.  Parsing uses
:mod:`xml.etree.ElementTree` after an :mod:`xml.parsers.expat` pre-pass that
rejects any DOCTYPE or ENTITY declaration, in any encoding, before anything is
expanded.  Failure messages and captured output are never retained.

A test is identified by ``(classname, name)``.  ``<failure>``, ``<error>``,
``<rerunFailure>`` and ``<rerunError>`` mean failed; ``<skipped>``, a
``status`` of ``notrun``/``skipped``/``disabled`` or a ``result`` of
``skipped``/``suppressed`` mean skipped; ``<flakyFailure>``/``<flakyError>``
mean passed after a failed attempt.  Repeated cases of one test within a run
are merged: failed beats passed beats skipped, a mix of passed and failed marks
the run as retried, and their durations are added.

Classification uses the runs in which a test executed (skipped and absent runs
are ignored):

- ``stable_pass``: every run passed, with no retries;
- ``stable_fail``: every run failed, with no retries;
- ``newly_regressed``: one or more passes followed only by failures, with no
  retries;
- ``flaky``: everything else, including a failure that was later fixed.

Tests that never executed are listed separately as skipped-only.  The pass rate
is the exact fraction passed / executed runs.  The duration p95 is the
nearest-rank 95th percentile of the per-run durations of executed runs.  The
flakiness score of a flaky test is the fraction of adjacent attempts whose
outcome differs (a retried run counts as two attempts); other tests score 0.

Deliberate limits: at most :data:`MAX_RUNS` runs; at most
:data:`MAX_DOCUMENT_SIZE` characters (or bytes) per document; a ``time`` value
is an unsigned decimal number (optional exponent or comma thousands grouping)
of at most :data:`MAX_DURATION_SECONDS` seconds and
:data:`MAX_DECIMAL_PLACES` decimal places.  Suite-level errors that belong to
no ``<testcase>`` are not reported.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_RUNS = 1000
MAX_DOCUMENT_SIZE = 10_000_000
MAX_DURATION_SECONDS = 1_000_000_000
MAX_DECIMAL_PLACES = 30

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError"})
_SKIPPED_STATUSES = frozenset({"notrun", "skipped", "disabled"})
_SKIPPED_RESULTS = frozenset({"skipped", "suppressed"})
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,4})?"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


class JUnitParseError(ValueError):
    """A JUnit XML document is empty, too large, malformed or invalid."""


class JUnitSecurityError(JUnitParseError):
    """A JUnit XML document declares a DOCTYPE or an ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """One test's outcome in one run.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``name`` is blank, ``outcome`` is unknown, ``duration``
            is out of range, or a skipped result is marked retried.  An empty
            ``classname`` is allowed because JUnit makes it optional.
    """

    classname: str
    name: str
    outcome: str
    duration: Decimal | None = None
    retried: bool = False

    def __post_init__(self) -> None:
        for field in ("classname", "name", "outcome"):
            if not isinstance(getattr(self, field), str):
                raise TypeError(f"{field} must be a str")
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if self.outcome not in (PASSED, FAILED, SKIPPED):
            raise ValueError("outcome must be passed, failed or skipped")
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")
        if self.retried and self.outcome == SKIPPED:
            raise ValueError("a skipped result cannot be retried")
        if self.duration is not None:
            if not isinstance(self.duration, Decimal):
                raise TypeError("duration must be a Decimal or None")
            _check_duration(self.duration)


@dataclass(frozen=True)
class CaseHistory:
    """One test's merged results, one per run containing it, oldest first.

    Raises:
        TypeError: if ``results`` is not a tuple of :class:`CaseResult`.
        ValueError: if ``results`` is empty or mixes different tests.
    """

    results: tuple[CaseResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not all(
            isinstance(result, CaseResult) for result in self.results
        ):
            raise TypeError("results must be a tuple of CaseResult")
        if not self.results:
            raise ValueError("results must not be empty")
        if len({(r.classname, r.name) for r in self.results}) != 1:
            raise ValueError("results must all belong to one test")

    @property
    def classname(self) -> str:
        """Class name of the test (may be empty)."""
        return self.results[0].classname

    @property
    def name(self) -> str:
        """Name of the test."""
        return self.results[0].name

    @property
    def passes(self) -> int:
        """Number of runs that passed."""
        return sum(r.outcome == PASSED for r in self.results)

    @property
    def failures(self) -> int:
        """Number of runs that failed."""
        return sum(r.outcome == FAILED for r in self.results)

    @property
    def skips(self) -> int:
        """Number of runs that skipped the test."""
        return sum(r.outcome == SKIPPED for r in self.results)

    @property
    def retried_runs(self) -> int:
        """Number of runs with both a passing and a failing attempt."""
        return sum(r.retried for r in self.results)

    @property
    def classification(self) -> str | None:
        """Classification constant, or ``None`` if the test never executed."""
        executed = [r.outcome for r in self.results if r.outcome != SKIPPED]
        if not executed:
            return None
        if self.retried_runs:
            return FLAKY
        if not self.failures:
            return STABLE_PASS
        if not self.passes:
            return STABLE_FAIL
        if PASSED not in executed[executed.index(FAILED) :]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact passed / executed ratio, or ``None`` if never executed."""
        executed = self.passes + self.failures
        return Fraction(self.passes, executed) if executed else None

    @property
    def flakiness(self) -> Fraction:
        """Share of adjacent attempts that differ; 0 unless flaky."""
        if self.classification != FLAKY:
            return Fraction(0)
        attempts: list[str] = []
        for result in self.results:
            if result.outcome == SKIPPED:
                continue
            if result.retried:
                attempts.append(FAILED if result.outcome == PASSED else PASSED)
            attempts.append(result.outcome)
        flips = sum(a != b for a, b in zip(attempts, attempts[1:]))
        return Fraction(flips, len(attempts) - 1)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank p95 of executed durations, or ``None`` if untimed."""
        samples = sorted(
            r.duration
            for r in self.results
            if r.outcome != SKIPPED and r.duration is not None
        )
        if not samples:
            return None
        return samples[(95 * len(samples) + 99) // 100 - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """Histories of every test seen across ``run_count`` runs.

    ``tests`` may be empty, because all runs can consist of empty suites.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is outside 1..:data:`MAX_RUNS`, a test
            appears twice, or a history is longer than ``run_count``.
    """

    run_count: int
    tests: tuple[CaseHistory, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_count, int) or isinstance(self.run_count, bool):
            raise TypeError("run_count must be an int")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError(f"run_count must be between 1 and {MAX_RUNS}")
        if not isinstance(self.tests, tuple) or not all(
            isinstance(test, CaseHistory) for test in self.tests
        ):
            raise TypeError("tests must be a tuple of CaseHistory")
        if len({(t.classname, t.name) for t in self.tests}) != len(self.tests):
            raise ValueError("tests must be unique")
        if any(len(t.results) > self.run_count for t in self.tests):
            raise ValueError("a history cannot be longer than run_count")

    @property
    def ranked(self) -> tuple[CaseHistory, ...]:
        """Executed tests: flakiest, then most failures, then by identity."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is not None),
                key=lambda t: (-t.flakiness, -t.failures, t.classname, t.name),
            )
        )

    @property
    def skipped_only(self) -> tuple[CaseHistory, ...]:
        """Tests that never executed, ordered by identity."""
        return tuple(
            sorted(
                (t for t in self.tests if t.classification is None),
                key=lambda t: (t.classname, t.name),
            )
        )


def _check_duration(value: Decimal) -> None:
    """Raise ``ValueError`` unless ``value`` is a supported duration."""
    if not value.is_finite() or value.is_signed():
        raise ValueError("duration must be finite and non-negative")
    if value > MAX_DURATION_SECONDS:
        raise ValueError(f"duration must not exceed {MAX_DURATION_SECONDS}")
    exponent = value.as_tuple().exponent
    if not -MAX_DECIMAL_PLACES <= exponent <= len(str(MAX_DURATION_SECONDS)):
        raise ValueError("duration has an unsupported precision")


def _reject_declaration(*_args: object) -> None:
    """Expat handler that stops parsing at a DOCTYPE or ENTITY declaration."""
    raise JUnitSecurityError("DOCTYPE and ENTITY declarations are not allowed")


def _load_root(document: str | bytes) -> ET.Element:
    """Safely turn a document into its root element."""
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be a str or bytes")
    if len(document) > MAX_DOCUMENT_SIZE:
        raise JUnitParseError(f"document exceeds {MAX_DOCUMENT_SIZE} characters")
    if isinstance(document, str):
        document = document.removeprefix(_BOM)
    if not document.strip():
        raise JUnitParseError("document is empty")
    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = _reject_declaration
    guard.EntityDeclHandler = _reject_declaration
    try:
        guard.Parse(document, True)
        return ET.fromstring(document)
    except JUnitSecurityError:
        raise
    except (expat.ExpatError, ET.ParseError, LookupError, ValueError):
        raise JUnitParseError("malformed XML or unsupported encoding") from None


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(text: str | None) -> Decimal | None:
    """Parse a ``time`` attribute; ``None`` means the attribute is absent."""
    if text is None:
        return None
    value = text.strip()
    if not _TIME_RE.fullmatch(value):
        raise JUnitParseError("testcase has an invalid time value")
    duration = Decimal(value.replace(",", ""))
    try:
        _check_duration(duration)
    except ValueError as exc:
        raise JUnitParseError(f"testcase time: {exc}") from None
    return duration


def _case_result(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitParseError("testcase is missing a name")
    tags = {_local_name(child.tag) for child in element}
    retried = False
    if tags & _FAILURE_TAGS:
        outcome = FAILED
    elif (
        "skipped" in tags
        or element.get("status") in _SKIPPED_STATUSES
        or element.get("result") in _SKIPPED_RESULTS
    ):
        outcome = SKIPPED
    else:
        outcome = PASSED
        retried = bool(tags & _RETRY_TAGS)
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        outcome=outcome,
        duration=_parse_duration(element.get("time")),
        retried=retried,
    )


def parse_junit_run(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its test cases in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``.  A document with no
    test cases (an empty suite) yields an empty tuple; an empty or blank
    document is an error.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        JUnitSecurityError: if it declares a DOCTYPE or ENTITY.
        JUnitParseError: if it is blank, too large, malformed, has another
            root element, or has a test case with a blank name or bad time.
    """
    root = _load_root(document)
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge(results: list[CaseResult]) -> CaseResult:
    """Merge the repeated results of one test within one run."""
    outcomes = {r.outcome for r in results}
    outcome = next(o for o in (FAILED, PASSED, SKIPPED) if o in outcomes)
    durations = [
        r.duration
        for r in results
        if r.duration is not None and (r.outcome != SKIPPED or outcome == SKIPPED)
    ]
    with localcontext() as context:
        context.prec = 100
        duration = sum(durations, Decimal(0)) if durations else None
    if duration is not None and duration > MAX_DURATION_SECONDS:
        raise ValueError("combined duration of a repeated test is out of range")
    return CaseResult(
        classname=results[0].classname,
        name=results[0].name,
        outcome=outcome,
        duration=duration,
        retried=any(r.retried for r in results) or {PASSED, FAILED} <= outcomes,
    )


def _check_run_sequence(value: object, label: str) -> None:
    """Require a non-empty list or tuple of at most :data:`MAX_RUNS` items."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple")
    if not 1 <= len(value) <= MAX_RUNS:
        raise ValueError(f"{label} must contain between 1 and {MAX_RUNS} runs")


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a report.

    An individual run may be empty (an empty suite); ``runs`` itself may not.

    Raises:
        TypeError: if ``runs`` or a run is not a list or tuple, or an item is
            not a :class:`CaseResult`.
        ValueError: if the number of runs is outside 1..:data:`MAX_RUNS`, or
            repeated cases add up to an out-of-range duration.
    """
    _check_run_sequence(runs, "runs")
    histories: dict[tuple[str, str], list[CaseResult]] = {}
    for run in runs:
        if not isinstance(run, (list, tuple)):
            raise TypeError("each run must be a list or tuple")
        grouped: dict[tuple[str, str], list[CaseResult]] = {}
        for result in run:
            if not isinstance(result, CaseResult):
                raise TypeError("each run item must be a CaseResult")
            grouped.setdefault((result.classname, result.name), []).append(result)
        for key, results in grouped.items():
            histories.setdefault(key, []).append(_merge(results))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(CaseHistory(tuple(histories[k])) for k in sorted(histories)),
    )


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse and aggregate JUnit XML documents, one per run, oldest first.

    Raises:
        TypeError: if ``documents`` is not a list or tuple of str/bytes.
        ValueError: if the number of documents is outside 1..:data:`MAX_RUNS`.
        JUnitParseError: (or :class:`JUnitSecurityError`) for a bad document;
            the message names its zero-based run index.
    """
    _check_run_sequence(documents, "documents")
    runs = []
    for index, document in enumerate(documents):
        try:
            runs.append(parse_junit_run(document))
        except JUnitParseError as exc:
            raise type(exc)(f"run {index}: {exc}") from None
    return aggregate_runs(runs)


def _format_fraction(value: Fraction) -> str:
    """Render an exact ratio as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _format_duration(value: Decimal | None) -> str | None:
    """Render a duration as a plain decimal without trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _check_report(report: object) -> None:
    """Require a :class:`FlakinessReport`."""
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Exact values are strings: ratios as ``"n/d"`` and durations as decimals.
    A report without tests yields empty lists.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    _check_report(report)
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "flakiness": _format_fraction(test.flakiness),
                "failures": test.failures,
                "passes": test.passes,
                "skips": test.skips,
                "retried_runs": test.retried_runs,
                "pass_rate": _format_fraction(test.pass_rate),
                "duration_p95_seconds": _format_duration(test.duration_p95),
            }
            for rank, test in enumerate(report.ranked, start=1)
        ],
        "skipped_only": [
            {"classname": t.classname, "name": t.name, "skips": t.skips}
            for t in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Escape free text so it stays inside one Markdown table cell."""
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a deterministic Markdown triage table.

    A report without executed tests says so instead of showing an empty table.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    _check_report(report)
    lines = ["# Flaky test triage", "", f"Runs analyzed: {report.run_count}", ""]
    if report.ranked:
        lines += [
            "| Rank | Class | Test | Classification | Flakiness | Failures "
            "| Pass rate | p95 (s) |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(report.ranked, start=1):
            duration = _format_duration(test.duration_p95)
            lines.append(
                f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
                f"| {test.classification} | {_format_fraction(test.flakiness)} "
                f"| {test.failures} | {_format_fraction(test.pass_rate)} "
                f"| {'-' if duration is None else duration} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test | Skips |"]
        lines.append("| --- | --- | ---: |")
        lines += [
            f"| {_cell(t.classname)} | {_cell(t.name)} | {t.skips} |"
            for t in report.skipped_only
        ]
    return "\n".join(lines) + "\n"

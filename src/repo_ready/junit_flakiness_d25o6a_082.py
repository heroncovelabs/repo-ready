"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

:func:`parse_junit_xml` turns one report into case results,
:func:`analyze_runs` aggregates reports given oldest first, and
:func:`render_json` / :func:`render_markdown` emit deterministic output.

A test is identified by its nearest enclosing suite name, class name and name.
Every test receives one classification, based only on its executed (that is,
not skipped) attempts in run order:

- ``stable_pass``: every attempt passed;
- ``stable_fail``: every attempt failed;
- ``newly_regressed``: passing runs followed only by failing runs;
- ``flaky``: any other mix, including a test that both passed and failed
  within one run, or that failed first and passed later;
- ``skipped``: never executed, so there is no evidence for the others.

Documents with a DOCTYPE or ENTITY declaration are rejected before the XML
parser sees them, so entities are never defined or expanded. Failure messages
and captured output are dropped, and errors never quote report content, so
secrets printed by tests do not leak into the results.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
OUTCOMES = frozenset({PASSED, FAILED, SKIPPED})

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_EXECUTED = "skipped"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_EXECUTED)

SCHEMA_VERSION = "1.0"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Maven Surefire records failed attempts of a test that passed on retry here.
_RETRIED_FAILURE_TAGS = frozenset({"flakyFailure", "flakyError"})

# Comments, CDATA and processing instructions are consumed whole, because a
# declaration quoted inside them is inert text. An unterminated one runs to the
# end of the input, which the XML parser then rejects as malformed.
_DECLARATION_RE = re.compile(
    r"<!--.*?(?:-->|\Z)"
    r"|<!\[CDATA\[.*?(?:\]\]>|\Z)"
    r"|<\?.*?(?:\?>|\Z)"
    r"|(?P<forbidden><!(?:DOCTYPE|ENTITY))",
    re.DOTALL | re.IGNORECASE,
)
# Plain or exponent notation, optionally with Surefire's thousands separators.
_DURATION_RE = re.compile(
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?"
)


@dataclass(frozen=True, order=True)
class CaseId:
    """Identity of a test across runs; ``suite`` and ``classname`` may be empty."""

    suite: str
    classname: str
    name: str

    def __str__(self) -> str:
        """Return the non-empty parts joined by ``::``."""
        return "::".join(part for part in (self.suite, self.classname, self.name) if part)


@dataclass(frozen=True)
class CaseResult:
    """One attempt at a test; ``duration`` is in seconds, ``None`` if unreported."""

    case_id: CaseId
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class RunOutcomes:
    """The outcomes of one test within one run, in report order."""

    run_id: str
    outcomes: tuple[str, ...]


@dataclass(frozen=True)
class CaseFlakiness:
    """Aggregated evidence for one test over all runs that reported it.

    ``transitions`` counts the pass/fail flips between consecutive executed
    attempts and ``duration_p95`` is the nearest-rank 95th percentile of their
    reported durations in seconds.
    """

    case_id: CaseId
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    duration_p95: float | None
    history: tuple[RunOutcomes, ...]

    @property
    def executed(self) -> int:
        """Number of attempts that were not skipped."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed attempts that passed, ``None`` if none ran."""
        return Fraction(self.passed, self.executed) if self.executed else None

    @property
    def flakiness(self) -> Fraction:
        """Exact share of possible flips that happened; zero unless flaky."""
        if self.classification != FLAKY:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Run identifiers, oldest first, and tests ranked most urgent first."""

    run_ids: tuple[str, ...]
    tests: tuple[CaseFlakiness, ...]

    def counts(self) -> dict[str, int]:
        """Return the number of tests for every classification, including zeros."""
        found = [test.classification for test in self.tests]
        return {name: found.count(name) for name in CLASSIFICATIONS}


def _local_name(element: ET.Element) -> str:
    """Return an element's tag without any ``{namespace}`` prefix."""
    return element.tag.rsplit("}", 1)[-1]


def _decode(document: str | bytes) -> str:
    """Return the document as text without a byte order mark."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML is not valid UTF-8") from None
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    return document.removeprefix(_BOM)


def _parse_root(text: str) -> ET.Element:
    """Parse declaration-free XML and return its JUnit root element."""
    # NUL is illegal in XML, but makes expat reinterpret the input as UTF-16,
    # which would hide a declaration from the pattern below.
    if "\0" in text:
        raise ValueError("malformed JUnit XML: NUL character")
    if any(match["forbidden"] for match in _DECLARATION_RE.finditer(text)):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    except UnicodeEncodeError:
        raise ValueError("malformed JUnit XML: unencodable character") from None
    if _local_name(root) not in _SUITE_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return root


def _iter_testcases(root: ET.Element) -> Iterator[tuple[str, ET.Element]]:
    """Yield ``(suite name, testcase)`` in document order, without recursion."""
    stack = [("", root)]
    while stack:
        suite, element = stack.pop()
        tag = _local_name(element)
        if tag == "testcase":
            yield suite, element
        elif tag in _SUITE_TAGS:
            if tag == "testsuite":
                suite = (element.get("name") or "").strip() or suite
            stack.extend((suite, child) for child in reversed(element))


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; a missing or blank one yields ``None``."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        duration = float(text.replace(",", "")) if _DURATION_RE.fullmatch(text) else math.nan
    except ValueError:  # the pattern also admits digitless text such as "."
        duration = math.nan
    if not math.isfinite(duration):
        raise ValueError("testcase time must be a finite, non-negative number of seconds")
    return duration


def _case_results(suite: str, testcase: ET.Element) -> Iterator[CaseResult]:
    """Yield the attempts recorded by one ``<testcase>``, oldest first."""
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("testcase without a name")
    case_id = CaseId(suite, (testcase.get("classname") or "").strip(), name)

    tags = [_local_name(child) for child in testcase]
    for tag in tags:
        if tag in _RETRIED_FAILURE_TAGS:
            yield CaseResult(case_id, FAILED, None)

    if not _FAILURE_TAGS.isdisjoint(tags):
        outcome = FAILED
    elif "skipped" in tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    yield CaseResult(case_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Suites may be nested and XML namespaces are ignored. ``bytes`` must be
    UTF-8. A ``<failure>`` or ``<error>`` child means failed, even next to a
    ``<skipped>`` one. Suites without test cases yield an empty tuple.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document declares a DOCTYPE or ENTITY, is empty or
            malformed, is not a JUnit report, or has a test case without a
            name or with an invalid ``time``.
    """
    root = _parse_root(_decode(document))
    return tuple(
        result
        for suite, testcase in _iter_testcases(root)
        for result in _case_results(suite, testcase)
    )


def classify_outcomes(runs: Sequence[Sequence[str]]) -> str:
    """Classify one test from its outcomes per run, oldest run first.

    Raises:
        ValueError: if an outcome is not ``passed``, ``failed`` or ``skipped``.
    """
    if any(outcome not in OUTCOMES for run in runs for outcome in run):
        raise ValueError(f"outcomes must be one of {', '.join(sorted(OUTCOMES))}")
    executed = [set(run) - {SKIPPED} for run in runs]
    executed = [outcomes for outcomes in executed if outcomes]
    if not executed:
        return NEVER_EXECUTED
    seen = set().union(*executed)
    if seen == {PASSED}:
        return STABLE_PASS
    if seen == {FAILED}:
        return STABLE_FAIL
    first_failure = next(i for i, outcomes in enumerate(executed) if FAILED in outcomes)
    if first_failure > 0 and all(outcomes == {FAILED} for outcomes in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def percentile_95(durations: Iterable[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` without durations.

    Nearest rank always returns an observed value, never an interpolation.
    """
    ordered = sorted(durations)
    if not ordered:
        return None
    rank = (95 * len(ordered) + 99) // 100  # integer ceiling of 0.95 * n
    return ordered[rank - 1]


def _aggregate(case_id: CaseId, runs: dict[str, list[CaseResult]]) -> CaseFlakiness:
    """Aggregate one test's results, keyed by run identifier in run order."""
    history = tuple(
        RunOutcomes(run_id, tuple(result.outcome for result in results))
        for run_id, results in runs.items()
    )
    attempts = [result for results in runs.values() for result in results]
    executed = [result for result in attempts if result.outcome != SKIPPED]
    passed = sum(result.outcome == PASSED for result in executed)
    return CaseFlakiness(
        case_id=case_id,
        classification=classify_outcomes([run.outcomes for run in history]),
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(attempts) - len(executed),
        transitions=sum(a.outcome != b.outcome for a, b in pairwise(executed)),
        duration_p95=percentile_95(
            result.duration for result in executed if result.duration is not None
        ),
        history=history,
    )


def analyze_runs(runs: Iterable[tuple[str, str | bytes]]) -> FlakinessReport:
    """Aggregate ``(run_id, JUnit XML)`` pairs, oldest run first.

    A run that does not report a test contributes no evidence about it. Tests
    are ranked by descending flakiness, then descending failure count, then
    identity, so the order of tests within the reports does not matter.

    Raises:
        TypeError: if a run identifier is not a string or a document is
            neither ``str`` nor ``bytes``.
        ValueError: if there are no runs, a run identifier is blank or
            repeated, or a report is rejected by :func:`parse_junit_xml`.
    """
    run_ids: list[str] = []
    collected: dict[CaseId, dict[str, list[CaseResult]]] = {}
    for run_id, document in runs:
        if not isinstance(run_id, str):
            raise TypeError(f"run_id must be str, not {type(run_id).__name__}")
        if not run_id.strip():
            raise ValueError("run_id must not be blank")
        if run_id in run_ids:
            raise ValueError(f"duplicate run_id {run_id!r}")
        run_ids.append(run_id)
        try:
            results = parse_junit_xml(document)
        except ValueError as exc:
            raise ValueError(f"run {run_id!r}: {exc}") from None
        for result in results:
            collected.setdefault(result.case_id, {}).setdefault(run_id, []).append(result)
    if not run_ids:
        raise ValueError("at least one run is required")

    tests = [_aggregate(case_id, results) for case_id, results in collected.items()]
    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.case_id))
    return FlakinessReport(tuple(run_ids), tuple(tests))


def _test_to_dict(rank: int, test: CaseFlakiness) -> dict[str, object]:
    """Return the JSON-ready form of one ranked test."""
    rate = test.pass_rate
    return {
        "classification": test.classification,
        "classname": test.case_id.classname,
        "duration_p95_seconds": test.duration_p95,
        "executed": test.executed,
        "failed": test.failed,
        "flakiness": float(test.flakiness),
        "history": [
            {"outcomes": list(run.outcomes), "run_id": run.run_id} for run in test.history
        ],
        "id": str(test.case_id),
        "name": test.case_id.name,
        "pass_rate": None if rate is None else float(rate),
        "pass_rate_exact": None if rate is None else f"{rate.numerator}/{rate.denominator}",
        "passed": test.passed,
        "rank": rank,
        "skipped": test.skipped,
        "suite": test.case_id.suite,
        "transitions": test.transitions,
    }


def render_json(report: FlakinessReport) -> str:
    """Render every test as JSON with sorted keys, in rank order."""
    payload = {
        "runs": list(report.run_ids),
        "schema_version": SCHEMA_VERSION,
        "summary": report.counts(),
        "tests": [_test_to_dict(rank, test) for rank, test in enumerate(report.tests, 1)],
    }
    return json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"


def _code_cell(text: str) -> str:
    """Return text as an inline code span that cannot break out of a table cell."""
    text = " ".join(text.split()).replace("|", "\\|")
    longest = max((len(ticks) for ticks in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if longest else ""
    return f"{fence}{padding}{text}{padding}{fence}"


def _triage_row(rank: int, test: CaseFlakiness) -> str:
    """Render one failing test as a Markdown table row."""
    p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}s"
    cells = (
        str(rank),
        _code_cell(str(test.case_id)),
        test.classification,
        f"{float(test.flakiness):.2%}",
        str(test.failed),
        f"{test.passed / test.executed:.2%} ({test.passed}/{test.executed})",
        str(test.skipped),
        p95,
    )
    return f"| {' | '.join(cells)} |"


def render_markdown(report: FlakinessReport) -> str:
    """Render classification counts and a ranked table of tests with failures.

    Tests that never failed need no triage: they appear in the counts only.
    """
    lines = [
        "# Test flakiness report",
        "",
        f"Runs analyzed: {len(report.run_ids)}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
        *(f"| {name} | {count} |" for name, count in report.counts().items()),
        "",
        "## Triage",
        "",
    ]
    rows = [_triage_row(rank, test) for rank, test in enumerate(report.tests, 1) if test.failed]
    if rows:
        lines += [
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate | Skipped | p95 |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            *rows,
        ]
    else:
        lines.append("No failing tests.")
    return "\n".join(lines) + "\n"

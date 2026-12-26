"""Classify flaky and regressed tests from JUnit XML reports of ordered CI runs.

:func:`analyze_junit_runs` takes one JUnit XML document per CI run, oldest
first, and returns a :class:`FlakinessReport`.  :func:`render_json` and
:func:`render_markdown` turn that report into deterministic output.

Every ``<testcase>`` is one *attempt*, so a test retried within a run has
several.  Skipped attempts, and runs a test is absent from, are not evidence:
they affect neither its classification, its pass rate nor its duration p95.
The remaining (*executed*) attempts determine the classification:

* ``stable_pass``: every executed attempt passed.
* ``stable_fail``: every executed attempt failed.
* ``newly_regressed``: one or more passing runs followed only by failing runs.
* ``flaky``: any other mixture, including a test that recovered after failing
  or that both passed and failed within a single run.
* ``skipped``: never executed, so none of the above can be determined.

The pass rate is an exact :class:`~fractions.Fraction`.  The duration p95 uses
the nearest-rank method, so it is always a duration that was really observed.
The flakiness score of a ``flaky`` test is the fraction of consecutive executed
attempts whose outcome changed; it is zero for every other classification.
Tests are ranked by descending flakiness score, then descending failure count,
then identifier.

Documents declaring a DOCTYPE (the only place entities can be declared) are
rejected by the XML parser hook itself, before any declaration is processed and
whatever the document encoding.  One bad document fails the whole analysis.
Failure messages and captured output are never retained.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CaseAttempt",
    "FlakinessReport",
    "JUnitParseError",
    "TestFlakiness",
    "UnsafeXMLError",
    "analyze_junit_runs",
    "classify_runs",
    "parse_junit_run",
    "render_json",
    "render_markdown",
]

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MIXED = "mixed"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# Order in which classification totals are reported.
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, SKIPPED)

_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", MIXED: "M", SKIPPED: "S", MISSING: "-"}
_FAILURE_TAGS = frozenset({"failure", "error"})
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_GROUPED_NUMBER_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_BACKTICKS_RE = re.compile(r"`+")


class JUnitParseError(ValueError):
    """A document is not a usable JUnit XML report."""


class UnsafeXMLError(JUnitParseError):
    """A document declares a DOCTYPE and may therefore define entities."""


@dataclass(frozen=True)
class CaseAttempt:
    """One ``<testcase>``: its identifier, outcome and duration if reported."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test.

    ``history`` holds one state per run, oldest first.  ``pass_rate`` and
    ``duration_p95_s`` are ``None`` when there is no data to compute them from.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95_s: float | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for ``run_count`` ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def totals(self) -> dict[str, int]:
        """Return the number of tests per classification, including zeros."""
        found = [test.classification for test in self.tests]
        return {name: found.count(name) for name in CLASSIFICATIONS}


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts parsing as soon as a DOCTYPE is opened."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is not allowed")


def _local_name(element: ET.Element) -> str:
    """Return an element's tag without any ``{namespace}`` prefix."""
    return element.tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, allowing ``1,234.5`` style grouping."""
    text = (raw or "").strip()
    if not text:
        return None
    if _GROUPED_NUMBER_RE.fullmatch(text):
        text = text.replace(",", "")
    try:
        seconds = float(text)
    except ValueError:
        raise JUnitParseError("testcase time must be a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise JUnitParseError("testcase time must be finite and non-negative")
    return seconds


def _parse_case(element: ET.Element, suite: str) -> CaseAttempt:
    """Convert one ``<testcase>`` found in the suite named ``suite``."""
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    if not name and not classname:
        raise JUnitParseError("testcase has neither a name nor a classname")
    identifier = ".".join(part for part in (classname or suite, name) if part)

    child_tags = {_local_name(child) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseAttempt(identifier, status, _parse_duration(element.get("time")))


def parse_junit_run(document: str | bytes) -> tuple[CaseAttempt, ...]:
    """Parse the JUnit XML report of one run into attempts in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites may be nested
    or empty and namespaces are ignored.  Tests are identified by
    ``classname.name``, with the nearest named suite standing in for a missing
    ``classname``.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        UnsafeXMLError: if the document declares a DOCTYPE.
        JUnitParseError: if the document is malformed or not a JUnit report.
            Messages never include document content.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    try:
        root = ET.fromstring(document, parser=ET.XMLParser(target=_NoDoctypeTreeBuilder()))
    except UnsafeXMLError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitParseError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (LookupError, ValueError):
        raise JUnitParseError("JUnit XML has an unsupported or invalid encoding") from None
    if _local_name(root) not in _SUITE_TAGS:
        raise JUnitParseError("JUnit XML root must be <testsuites> or <testsuite>")

    attempts: list[CaseAttempt] = []
    stack = [(root, "")]
    while stack:
        element, suite = stack.pop()
        tag = _local_name(element)
        if tag == "testcase":
            attempts.append(_parse_case(element, suite))
            continue
        if tag == "testsuite":
            suite = (element.get("name") or "").strip() or suite
        stack.extend((child, suite) for child in reversed(element))
    return tuple(attempts)


def _run_state(attempts: Sequence[CaseAttempt]) -> str:
    """Summarise all attempts of one test within one run."""
    statuses = {attempt.status for attempt in attempts}
    if not statuses:
        return MISSING
    executed = statuses - {SKIPPED}
    if not executed:
        return SKIPPED
    return MIXED if len(executed) > 1 else executed.pop()


def _count_flips(outcomes: Sequence[str]) -> int:
    """Count changes between consecutive outcomes."""
    return sum(before != after for before, after in zip(outcomes, outcomes[1:]))


def _classify(history: Sequence[str]) -> str:
    """Classify a test from its per-run states, oldest first."""
    states = [state for state in history if state not in (SKIPPED, MISSING)]
    if not states:
        return SKIPPED
    if set(states) == {PASSED}:
        return STABLE_PASS
    if set(states) == {FAILED}:
        return STABLE_FAIL
    if MIXED not in states and states[0] == PASSED and _count_flips(states) == 1:
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(durations: Iterable[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` without data."""
    ordered = sorted(durations)
    if not ordered:
        return None
    rank = (95 * len(ordered) + 99) // 100  # integer ceil(0.95 * n)
    return ordered[rank - 1]


def _aggregate(identifier: str, runs: Sequence[Sequence[CaseAttempt]]) -> TestFlakiness:
    """Aggregate the attempts of one test, grouped by run."""
    attempts = [attempt for run in runs for attempt in run]
    executed = [attempt for attempt in attempts if attempt.status != SKIPPED]
    outcomes = [attempt.status for attempt in executed]
    passed = outcomes.count(PASSED)
    history = tuple(_run_state(run) for run in runs)
    classification = _classify(history)
    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(attempts) - len(executed),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        flakiness=(
            Fraction(_count_flips(outcomes), len(outcomes) - 1)
            if classification == FLAKY
            else Fraction(0)
        ),
        duration_p95_s=_nearest_rank_p95(
            attempt.duration_s for attempt in executed if attempt.duration_s is not None
        ),
        history=history,
    )


def classify_runs(runs: Iterable[Iterable[CaseAttempt]]) -> FlakinessReport:
    """Aggregate parsed runs, oldest first, into a ranked report."""
    by_test: dict[str, dict[int, list[CaseAttempt]]] = {}
    run_count = 0
    for index, run in enumerate(runs):
        run_count = index + 1
        for attempt in run:
            by_test.setdefault(attempt.identifier, {}).setdefault(index, []).append(attempt)

    tests = [
        _aggregate(identifier, [grouped.get(index, []) for index in range(run_count)])
        for identifier, grouped in by_test.items()
    ]
    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(run_count=run_count, tests=tuple(tests))


def analyze_junit_runs(documents: Iterable[str | bytes]) -> FlakinessReport:
    """Parse one JUnit XML document per CI run, oldest first, and classify tests.

    Raises ``TypeError`` when given a single document instead of an iterable of
    them, and otherwise whatever :func:`parse_junit_run` raises.
    """
    if isinstance(documents, (str, bytes)):
        raise TypeError("documents must be an iterable of JUnit XML documents")
    return classify_runs([parse_junit_run(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and tests in ranked order.

    ``pass_rate`` and ``flakiness`` are floats for convenience; the matching
    ``*_exact`` keys carry the reduced fraction as a string.
    """
    payload = {
        "run_count": report.run_count,
        "test_count": len(report.tests),
        "totals": report.totals(),
        "tests": [
            {
                "id": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": None if test.pass_rate is None else float(test.pass_rate),
                "pass_rate_exact": None if test.pass_rate is None else str(test.pass_rate),
                "flakiness": float(test.flakiness),
                "flakiness_exact": str(test.flakiness),
                "duration_p95_s": test.duration_p95_s,
                "history": list(test.history),
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _code_cell(text: str) -> str:
    """Render untrusted text as a code span that cannot break out of its cell."""
    flat = " ".join(text.split()).replace("|", "\\|")
    longest = max((len(run) for run in _BACKTICKS_RE.findall(flat)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if longest else ""
    return f"{fence}{padding}{flat}{padding}{fence}"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    totals = ", ".join(f"{name}: {count}" for name, count in report.totals().items())
    lines = [
        "# Test flakiness triage",
        "",
        f"Runs: {report.run_count} | Tests: {len(report.tests)}",
        "",
        totals,
        "",
    ]
    if not report.tests:
        lines.append("No test cases found.")
        return "\n".join(lines) + "\n"

    lines += [
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        executed = test.passed + test.failed
        pass_rate = (
            "n/a"
            if test.pass_rate is None
            else f"{float(test.pass_rate):.2%} ({test.passed}/{executed})"
        )
        p95 = "n/a" if test.duration_p95_s is None else str(test.duration_p95_s)
        history = " ".join(_HISTORY_SYMBOLS[state] for state in test.history)
        lines.append(
            f"| {rank} | {_code_cell(test.identifier)} | {test.classification} "
            f"| {float(test.flakiness):.2%} | {test.failed} | {pass_rate} | {p95} "
            f"| `{history}` |"
        )
    lines += [
        "",
        "History is oldest run first: P passed, F failed, M mixed within the run, "
        "S skipped, - missing.",
    ]
    return "\n".join(lines) + "\n"

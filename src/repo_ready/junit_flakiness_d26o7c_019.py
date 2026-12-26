"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

:func:`parse_junit_runs` parses ``(run_id, xml_text)`` pairs, oldest first,
:func:`classify_runs` aggregates them into a :class:`FlakinessReport`, and
:func:`render_json` / :func:`render_markdown` emit the ranked result.

Every executed test gets exactly one classification:

``stable_pass``
    Every attempt passed.
``stable_fail``
    Every attempt failed.
``newly_regressed``
    One or more passing runs followed only by failing runs, up to the last run
    that executed the test.
``flaky``
    Any other mix of passes and failures, including a test that both passed
    and failed within a single run and one that recovered after failing.

An attempt is one execution of a test.  A run may hold several: repeated
``<testcase>`` elements with the same identifier, or Surefire's
``rerunFailure``/``flakyFailure`` (and ``...Error``) children.  Skipped results
and runs that lack the test are not attempts, so they affect neither the
classification, the pass rate nor the durations.  A test that never executed
has no pass rate and is listed in ``never_executed`` instead of classified.

Pass rate and flakiness are exact fractions.  Flakiness is the share of
consecutive attempts whose outcome changed; it is zero for every test not
classified ``flaky``, because a single regression is not flakiness.  The p95
is the linearly interpolated 95th percentile of the executed durations.

Documents declaring a DOCTYPE (the only place an ENTITY can be declared) are
rejected before they reach the XML parser.  Failure messages and captured
output are dropped so secrets printed by tests do not reach the reports.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MIXED = "mixed"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

#: Every classification, in the order summaries list them.
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_RERUN_TAGS = frozenset({"rerunFailure", "rerunError"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_GROUPED_NUMBER_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``outcomes`` holds one :data:`PASSED` or :data:`FAILED` per attempt, or
    just :data:`SKIPPED`.  ``duration_s`` is ``None`` when the report gives no
    usable time.
    """

    identifier: str
    outcomes: tuple[str, ...]
    duration_s: float | None


@dataclass(frozen=True)
class RunReport:
    """The test cases of one CI run, in document order."""

    run_id: str
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated statistics of one executed test.

    ``passed`` and ``failed`` count attempts and ``skipped`` counts skipped
    results.  ``history`` has one entry per run, oldest first: :data:`PASSED`,
    :data:`FAILED`, :data:`MIXED`, :data:`SKIPPED` or :data:`MISSING`.
    """

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    duration_p95_s: float | None
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of attempts that passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed attempts that passed."""
        return Fraction(self.passed, self.executed)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": _ratio(self.pass_rate),
            "flakiness": float(self.flakiness),
            "flakiness_exact": _ratio(self.flakiness),
            "duration_p95_s": self.duration_p95_s,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Outcome of :func:`classify_runs`.

    ``tests`` are ranked by descending flakiness, then descending failure
    count, then identifier.  ``run_ids`` keep the order of the runs and
    ``never_executed`` is sorted.
    """

    run_ids: tuple[str, ...]
    tests: tuple[FlakinessRecord, ...]
    never_executed: tuple[str, ...]

    @property
    def totals(self) -> dict[str, int]:
        """Number of tests per classification, in :data:`CLASSIFICATIONS` order."""
        return {
            name: sum(test.classification == name for test in self.tests)
            for name in CLASSIFICATIONS
        }

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "runs": list(self.run_ids),
            "totals": self.totals,
            "tests": [test.to_dict() for test in self.tests],
            "never_executed": list(self.never_executed),
        }


def _ratio(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_declarations(text: str) -> None:
    """Raise ``ValueError`` if a ``<!...`` declaration precedes the root element.

    XML allows a DOCTYPE only after the XML declaration, comments, processing
    instructions and whitespace, so skipping those finds any DOCTYPE while
    leaving the same characters inside CDATA or comments alone.
    """
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if text.startswith("<!--", position):
            start, terminator = position + 4, "-->"
        elif text.startswith("<?", position):
            start, terminator = position + 2, "?>"
        else:
            break
        end = text.find(terminator, start)
        if end < 0:
            return  # unterminated: the XML parser reports it as malformed
        position = end + len(terminator)
    if text.startswith("<!", position):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is not allowed")


def _parse_duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute; unusable or negative values yield ``None``."""
    text = (value or "").strip()
    if _GROUPED_NUMBER_RE.fullmatch(text):
        text = text.replace(",", "")
    try:
        duration = float(text)
    except ValueError:
        return None
    return duration if math.isfinite(duration) and duration >= 0 else None


def _case_result(testcase: ET.Element, suite: str) -> CaseResult:
    """Convert one ``<testcase>``; ``suite`` stands in for a missing classname."""
    name = (testcase.get("name") or "").strip()
    group = (testcase.get("classname") or "").strip() or suite
    identifier = ".".join(part for part in (group, name) if part) or "<unnamed>"

    tags = [_local_name(child.tag) for child in testcase]
    outcomes: tuple[str, ...]
    if any(tag in _FAILURE_TAGS for tag in tags):
        outcomes = (FAILED,) * (1 + sum(tag in _RERUN_TAGS for tag in tags))
    elif "skipped" in tags:
        outcomes = (SKIPPED,)
    else:
        outcomes = (FAILED,) * sum(tag in _FLAKY_TAGS for tag in tags) + (PASSED,)
    return CaseResult(identifier, outcomes, _parse_duration(testcase.get("time")))


def parse_junit_run(run_id: str, xml_text: str) -> RunReport:
    """Parse the JUnit XML report of one CI run.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites may nest and
    XML namespaces are ignored.  Identifiers are ``classname.name``, using the
    nearest named suite when a case has no classname.  Empty suites yield a
    run without cases.

    Raises:
        TypeError: if either argument is not a string.
        ValueError: if ``run_id`` is blank, or the document declares a DOCTYPE
            or ENTITY, is not well-formed, or has another root element.  The
            message never includes document content.
    """
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a str")
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not run_id.strip():
        raise ValueError("run_id must not be blank")

    # Strip every BOM: the XML parser skips one itself, so a leftover would hide
    # a DOCTYPE from the check below.
    text = xml_text.lstrip(_BOM)
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    cases: list[CaseResult] = []
    pending = [(root, "")]
    while pending:
        element, suite = pending.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            cases.append(_case_result(element, suite))
            continue
        if tag == "testsuite":
            suite = (element.get("name") or "").strip() or suite
        pending.extend((child, suite) for child in reversed(element))
    return RunReport(run_id, tuple(cases))


def parse_junit_runs(reports: Iterable[tuple[str, str]]) -> tuple[RunReport, ...]:
    """Parse ``(run_id, xml_text)`` pairs, given oldest run first.

    One invalid report fails the whole call; see :func:`parse_junit_run`.
    """
    return tuple(parse_junit_run(run_id, xml_text) for run_id, xml_text in reports)


def _run_outcome(attempts: list[str], skipped: int) -> str:
    """Collapse one run's attempts at a test into a history entry."""
    if attempts:
        return attempts[0] if len(set(attempts)) == 1 else MIXED
    return SKIPPED if skipped else MISSING


def _classify(history: Iterable[str]) -> str:
    """Classify a history holding at least one executed run."""
    executed = [outcome for outcome in history if outcome not in (SKIPPED, MISSING)]
    kinds = set(executed)
    if kinds == {PASSED}:
        return STABLE_PASS
    if kinds == {FAILED}:
        return STABLE_FAIL
    if MIXED not in kinds and executed[0] == PASSED:
        first_failure = executed.index(FAILED)
        if PASSED not in executed[first_failure:]:
            return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Iterable[float]) -> float | None:
    """Linearly interpolated 95th percentile, computed without rounding error."""
    # ``str`` recovers the decimal value written in the report.
    ordered = sorted(Fraction(str(duration)) for duration in durations)
    if not ordered:
        return None
    position = Fraction(95 * (len(ordered) - 1), 100)
    lower = math.floor(position)
    upper = math.ceil(position)
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


def classify_runs(runs: Iterable[RunReport]) -> FlakinessReport:
    """Aggregate ``runs``, given oldest first, into a ranked report.

    Raises:
        ValueError: if two runs share a ``run_id``.
    """
    ordered_runs = tuple(runs)
    run_ids = tuple(run.run_id for run in ordered_runs)
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("run ids must be unique")

    by_test: dict[str, list[tuple[int, CaseResult]]] = {}
    for index, run in enumerate(ordered_runs):
        for case in run.cases:
            by_test.setdefault(case.identifier, []).append((index, case))

    records: list[FlakinessRecord] = []
    never_executed: list[str] = []
    for identifier, results in by_test.items():
        attempts: list[list[str]] = [[] for _ in ordered_runs]
        skips = [0] * len(ordered_runs)
        durations: list[float] = []
        for index, case in results:
            if SKIPPED in case.outcomes:
                skips[index] += 1
                continue
            attempts[index].extend(case.outcomes)
            if case.duration_s is not None:
                durations.append(case.duration_s)

        sequence = [outcome for run_attempts in attempts for outcome in run_attempts]
        if not sequence:
            never_executed.append(identifier)
            continue
        history = tuple(map(_run_outcome, attempts, skips))
        classification = _classify(history)
        flakiness = Fraction(0)
        if classification == FLAKY:
            flips = sum(a != b for a, b in zip(sequence, sequence[1:]))
            flakiness = Fraction(flips, len(sequence) - 1)
        records.append(
            FlakinessRecord(
                identifier=identifier,
                classification=classification,
                passed=sequence.count(PASSED),
                failed=sequence.count(FAILED),
                skipped=sum(skips),
                flakiness=flakiness,
                duration_p95_s=_p95(durations),
                history=history,
            )
        )

    records.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(run_ids, tuple(records), tuple(sorted(never_executed)))


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as JSON with sorted keys and ranked tests."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _code_cell(text: str) -> str:
    """Quote ``text`` as a Markdown code span that is safe in a table cell."""
    text = " ".join(text.split())
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if longest else ""
    escaped = text.replace("|", "\\|")
    return f"{fence}{padding}{escaped}{padding}{fence}"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as Markdown: a summary table and a ranked triage table."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {len(report.run_ids)}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in report.totals.items())
    lines.extend(["", "## Ranked tests", ""])
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            p95 = "n/a" if test.duration_p95_s is None else f"{test.duration_p95_s:.3f}"
            lines.append(
                f"| {rank} | {_code_cell(test.identifier)} | {test.classification} "
                f"| {float(test.flakiness):.2%} | {test.failed} "
                f"| {test.passed}/{test.executed} ({float(test.pass_rate):.2%}) | {p95} |"
            )
    else:
        lines.append("No executed tests.")
    if report.never_executed:
        lines.extend(["", "## Never executed", "", "| Test |", "| --- |"])
        lines.extend(f"| {_code_cell(name)} |" for name in report.never_executed)
    return "\n".join(lines) + "\n"

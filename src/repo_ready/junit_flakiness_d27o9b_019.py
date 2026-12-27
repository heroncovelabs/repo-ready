"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document (``<testsuites>`` or ``<testsuite>``
root).  :func:`analyze_runs` takes the runs in chronological order and
classifies every test that was executed at least once as one of:

``stable_pass``
    passed in every run where it was executed.
``stable_fail``
    failed in every run where it was executed.
``newly_regressed``
    passed in one or more runs, then failed in every later executed run
    (a single pass-to-fail transition, never flipped back).
``flaky``
    any other mixed history (outcomes flip between pass and fail).

Skipped and absent runs do not count as executions.  Tests that were never
executed (only skipped or absent) are not classified; they are listed in
:attr:`FlakinessReport.skipped_only` instead.

XML is parsed with :mod:`xml.etree.ElementTree` through an ``XMLParser`` whose
target rejects the ``doctype`` callback.  The parser itself reports every
``<!DOCTYPE>`` (the only place entities can be declared), including UTF-16
documents without a byte order mark, so no entity is ever defined or
expanded.  Documents are rejected fail-closed with :class:`JUnitError`.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_HISTORY_CODE = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# A single pass-to-fail transition: one or more passes, then one or more fails.
_NEWLY_REGRESSED_RE = re.compile(r"P+F+\Z")


class JUnitError(ValueError):
    """Raised for JUnit XML that is malformed, unsafe or unsupported."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: ANN001 - expat callback
        raise JUnitError("JUnit XML with a DOCTYPE or ENTITY declaration is not allowed")


@dataclass(frozen=True)
class CaseRecord:
    """One ``<testcase>`` element as it appears in a single run."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestTriage:
    """Aggregated multi-run history and classification of one test."""

    identifier: str
    classification: str
    run_count: int
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    absent_runs: int
    pass_rate: float
    pass_rate_fraction: str
    flakiness: float
    duration_p95_s: float
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` holds every classified test, ranked by flakiness (descending),
    then failed-run count (descending), then identifier (ascending).
    ``skipped_only`` lists sorted identifiers that were never executed.
    """

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of classified tests per classification, zero-filled."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _parse_duration(raw: str | None, identifier: str) -> float:
    if raw is None or raw.strip() == "":
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitError(f"invalid time attribute for test {identifier!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitError(f"invalid time attribute for test {identifier!r}")
    return value


def parse_junit_cases(document: bytes | str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML document into its test cases, in document order.

    Raises :class:`JUnitError` for DOCTYPE/ENTITY payloads, malformed XML,
    an unexpected root element or invalid ``time`` attributes.
    """
    if not isinstance(document, (bytes, str)):
        raise TypeError("JUnit document must be bytes or str")
    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except JUnitError:
        raise
    except ET.ParseError as exc:
        raise JUnitError("malformed JUnit XML") from exc

    if root.tag not in _ROOT_TAGS:
        raise JUnitError(f"unexpected JUnit root element {root.tag!r}")

    cases: list[CaseRecord] = []
    for element in root.iter("testcase"):
        name = element.get("name", "")
        classname = element.get("classname", "")
        identifier = f"{classname}.{name}" if classname else name
        children = {child.tag for child in element}
        if children & _FAILURE_TAGS:
            status = FAILED
        elif children & _SKIPPED_TAGS:
            status = SKIPPED
        else:
            status = PASSED
        cases.append(
            CaseRecord(
                identifier=identifier,
                status=status,
                duration_s=_parse_duration(element.get("time"), identifier),
            )
        )
    return tuple(cases)


def _run_outcomes(cases: Iterable[CaseRecord]) -> dict[str, tuple[str, float]]:
    """Merge duplicate identifiers within one run.

    A failure anywhere wins, then a pass, then skipped.  Durations are summed.
    """
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        if case.identifier in merged:
            status, total = merged[case.identifier]
            if FAILED in (status, case.status):
                status = FAILED
            elif PASSED in (status, case.status):
                status = PASSED
            merged[case.identifier] = (status, total + case.duration_s)
        else:
            merged[case.identifier] = (case.status, case.duration_s)
    return merged


def _nearest_rank_p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), exact integer math
    return ordered[rank - 1]


def _triage(identifier: str, statuses: list[str | None], durations: list[float | None]) -> TestTriage | None:
    executed = [s for s in statuses if s in (PASSED, FAILED)]
    if not executed:
        return None
    passed = sum(1 for s in executed if s == PASSED)
    failed = len(executed) - passed
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif _NEWLY_REGRESSED_RE.match("".join(_HISTORY_CODE[s] for s in executed)):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    executed_durations = [
        d for s, d in zip(statuses, durations) if s in (PASSED, FAILED) and d is not None
    ]
    return TestTriage(
        identifier=identifier,
        classification=classification,
        run_count=len(statuses),
        executed_runs=len(executed),
        passed_runs=passed,
        failed_runs=failed,
        skipped_runs=sum(1 for s in statuses if s == SKIPPED),
        absent_runs=sum(1 for s in statuses if s is None),
        pass_rate=passed / len(executed),
        pass_rate_fraction=f"{passed}/{len(executed)}",
        flakiness=flips / (len(executed) - 1) if len(executed) > 1 else 0.0,
        duration_p95_s=_nearest_rank_p95(executed_durations),
        history="".join(_HISTORY_CODE[s] for s in statuses),
    )


def analyze_runs(runs: Iterable[bytes | str]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in chronological order.

    Each element of ``runs`` is one CI run.  An empty ``runs`` yields an empty
    report; a run without test cases still counts toward ``run_count``.
    """
    outcomes_per_run = [_run_outcomes(parse_junit_cases(doc)) for doc in runs]
    identifiers = sorted({ident for run in outcomes_per_run for ident in run})

    tests: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        statuses: list[str | None] = []
        durations: list[float | None] = []
        for run in outcomes_per_run:
            if identifier in run:
                status, duration = run[identifier]
                statuses.append(status)
                durations.append(duration)
            else:
                statuses.append(None)
                durations.append(None)
        triage = _triage(identifier, statuses, durations)
        if triage is None:
            skipped_only.append(identifier)
        else:
            tests.append(triage)

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(
        run_count=len(outcomes_per_run),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def report_to_dict(report: FlakinessReport) -> dict:
    """Plain-dict form of a report, ranked as in ``report.tests``."""
    return {
        "run_count": report.run_count,
        "classification_counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": t.identifier,
                "classification": t.classification,
                "run_count": t.run_count,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "absent_runs": t.absent_runs,
                "pass_rate": t.pass_rate,
                "pass_rate_fraction": t.pass_rate_fraction,
                "flakiness": t.flakiness,
                "duration_p95_s": t.duration_p95_s,
                "history": t.history,
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage: summary counts plus a table ranked like ``report.tests``."""
    counts = report.counts()
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {counts[name]} |" for name in CLASSIFICATIONS]
    lines += [
        "",
        "## Ranked tests",
        "",
    ]
    if not report.tests:
        lines.append("_No classified tests._")
    else:
        lines += [
            "| Rank | Test | Classification | Pass rate | Passed/Executed | Flakiness | Failed runs | p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, t in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
                f"| {t.pass_rate:.4f} | {t.pass_rate_fraction} | {t.flakiness:.4f} "
                f"| {t.failed_runs} | {t.duration_p95_s:.3f} | {t.history} |"
            )
    if report.skipped_only:
        lines += ["", "## Never executed (skipped or absent in every run)", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"

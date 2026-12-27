"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``aggregate_runs`` takes JUnit XML reports of several CI runs in run order
(oldest first) and classifies every test identifier as:

* ``stable_pass``      - executed at least once and never failed;
* ``stable_fail``      - executed at least once and never passed;
* ``newly_regressed``  - passed in every executed run up to a point, then
  failed in every executed run after it (exactly one pass-to-fail
  transition, starting from a pass);
* ``flaky``            - any other mix of passing and failing executed runs.

Skipped executions are excluded from pass rates, transitions and durations.
Tests that were only ever skipped cannot be classified and are listed by
identifier under ``skipped_only_tests``.

Within one run, a test identifier that appears several times is failed if any
occurrence failed, otherwise passed if any occurrence passed, otherwise
skipped.  A missing ``time`` attribute counts as 0 seconds; a non-numeric,
negative or non-finite one is rejected.

JUnit XML is parsed with :mod:`xml.etree.ElementTree` through an
``XMLParser`` whose target refuses the DOCTYPE event.  The parser itself
recognises the document encoding (including UTF-16 without a byte order mark),
so the refusal does not depend on any text search.  Any DOCTYPE, and therefore
any ENTITY declaration, makes the whole report fail closed.  Error messages
never echo document content.

Output is independent of input run order only where order is meaningful; the
run order given is used for transitions.  Ranking, JSON and Markdown output are
deterministic for a given input.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class _RejectingTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE event, the only place entities
    can be declared."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class RunOutcome:
    """Normalized outcome of one test identifier within one run."""

    status: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flake_rate: Fraction
    p95_s: float
    rank: int = 0


@dataclass(frozen=True)
class FlakinessReport:
    """Result of aggregating several CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only_tests: tuple[str, ...]
    counts: Mapping[str, int] = field(default_factory=dict)


def parse_junit_run(document: str | bytes) -> dict[str, RunOutcome]:
    """Parse one JUnit XML report into ``{identifier: RunOutcome}``.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE/ENTITY declaration, is not
            well-formed, or has an invalid ``time`` attribute.

    Blank input is an empty report and yields ``{}``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    if not document.strip():
        return {}
    parser = ET.XMLParser(target=_RejectingTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except ValueError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    per_identifier: dict[str, list[RunOutcome]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, outcome = _testcase_outcome(element)
        per_identifier.setdefault(identifier, []).append(outcome)

    return {
        identifier: _merge_occurrences(outcomes)
        for identifier, outcomes in per_identifier.items()
    }


def aggregate_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML reports given in run order (oldest first).

    An empty sequence, or runs without testcases, yield an empty report.
    """
    outcomes_by_run = [parse_junit_run(run) for run in runs]

    histories: dict[str, list[RunOutcome]] = {}
    for run_outcomes in outcomes_by_run:
        for identifier, outcome in run_outcomes.items():
            histories.setdefault(identifier, []).append(outcome)

    classified: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(histories):
        stats = _test_stats(identifier, histories[identifier])
        if stats is None:
            skipped_only.append(identifier)
        else:
            classified.append(stats)

    ranked = sorted(
        classified,
        key=lambda t: (-t.flake_rate, -t.failed, t.identifier),
    )
    tests = tuple(
        _with_rank(test, position) for position, test in enumerate(ranked, start=1)
    )
    counts = {cls: 0 for cls in CLASSES}
    for test in tests:
        counts[test.classification] += 1
    return FlakinessReport(
        run_count=len(outcomes_by_run),
        tests=tests,
        skipped_only_tests=tuple(skipped_only),
        counts=counts,
    )


def to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic JSON (sorted keys)."""
    payload: dict[str, Any] = {
        "run_count": report.run_count,
        "counts": {cls: report.counts.get(cls, 0) for cls in CLASSES},
        "skipped_only_tests": list(report.skipped_only_tests),
        "tests": [
            {
                "rank": test.rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "runs": test.runs,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": float(test.pass_rate),
                "flake_rate": float(test.flake_rate),
                "failure_count": test.failed,
                "p95_s": test.p95_s,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, ranked by flakiness and
    failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed "
        "| Pass rate | Flake rate | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for test in report.tests:
        lines.append(
            "| {rank} | {name} | {cls} | {executed} | {passed} | {failed} "
            "| {pass_rate} | {flake_rate} | {transitions} | {p95:.6f} |".format(
                rank=test.rank,
                name=_escape_cell(test.identifier),
                cls=test.classification,
                executed=test.executed,
                passed=test.passed,
                failed=test.failed,
                pass_rate=_format_fraction(test.pass_rate),
                flake_rate=_format_fraction(test.flake_rate),
                transitions=test.transitions,
                p95=test.p95_s,
            )
        )
    if report.skipped_only_tests:
        lines.extend(["", "Skipped in every run (unclassified):", ""])
        lines.extend(f"- {_escape_cell(name)}" for name in report.skipped_only_tests)
    return "\n".join(lines) + "\n"


# --- internals -------------------------------------------------------------


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _testcase_outcome(element: ET.Element) -> tuple[str, RunOutcome]:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return identifier, RunOutcome(status=status, duration_s=_duration(element))


def _duration(element: ET.Element) -> float:
    raw = element.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


_STATUS_PRECEDENCE = {FAILED: 0, PASSED: 1, SKIPPED: 2}


def _merge_occurrences(outcomes: list[RunOutcome]) -> RunOutcome:
    """Collapse repeated identifiers within one run."""
    status = min((o.status for o in outcomes), key=_STATUS_PRECEDENCE.__getitem__)
    executed = [o for o in outcomes if o.status != SKIPPED]
    duration = sum(o.duration_s for o in executed) if executed else 0.0
    return RunOutcome(status=status, duration_s=duration)


def _test_stats(identifier: str, history: list[RunOutcome]) -> TestFlakiness | None:
    executed = [o for o in history if o.status != SKIPPED]
    if not executed:
        return None

    statuses = [o.status for o in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and statuses[0] == PASSED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flake_rate = (
        Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0)
    )
    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        runs=len(history),
        executed=len(executed),
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        flake_rate=flake_rate,
        p95_s=_nearest_rank_p95(sorted(o.duration_s for o in executed)),
    )


def _nearest_rank_p95(sorted_values: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sorted list."""
    n = len(sorted_values)
    rank = -(-95 * n // 100)  # ceil(0.95 * n) using exact integer arithmetic
    return sorted_values[rank - 1]


def _with_rank(test: TestFlakiness, rank: int) -> TestFlakiness:
    return replace(test, rank=rank)


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_runs`` takes the JUnit XML reports of several CI runs, in the order
the runs happened, and classifies every test that was executed at least once:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: the test passed in one or more earlier runs and then
  failed in every executed run since (a single pass-to-fail transition that
  is still in effect at the latest run).
* ``flaky``: any other mix of passes and failures, such as alternating
  outcomes or a fail-then-pass recovery.

Skipped outcomes are excluded from the pass rate and from classification; a
run in which a test is absent is also ignored.  A test that was skipped in
every run it appears in has no executed outcome and is counted as
unclassified rather than classified.

Each run is parsed with :mod:`xml.etree.ElementTree`.  The parser is given a
``TreeBuilder`` whose ``doctype`` hook raises, so any DOCTYPE declaration (the
only place an entity can be declared) is refused by the parser itself.  This
also covers UTF-16 documents with or without a byte order mark, which expat
recognises on its own.  Malformed input and rejected DOCTYPEs raise
``ValueError`` without echoing document content.

Outputs are deterministic: tests are ranked by flakiness score, then by the
number of failed runs, then by identifier, and the JSON uses sorted keys.
Exact values (pass rates and flakiness scores) are emitted as ``"p/q"``
strings built from :class:`fractions.Fraction`.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_UNNAMED = "<unnamed>"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_STATUS_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
# When a test appears more than once in one run, the worst status wins.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class DoctypeRejectedError(ValueError):
    """Raised by the parser target when a DOCTYPE declaration is seen."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError("JUnit XML with a DOCTYPE declaration is rejected")


@dataclass(frozen=True)
class RunCaseResult:
    """The merged outcome of one test identifier within one CI run."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Cross-run statistics and classification for one test identifier.

    ``history`` holds one character per run in which the test was present:
    ``P`` passed, ``F`` failed, ``S`` skipped.  ``pass_rate`` is passed over
    executed runs and ``flakiness_score`` is exact; both are emitted unreduced
    or as ``"p/q"`` strings so no information is lost.  ``flakiness_score`` is the
    number of adjacent outcome changes divided by the number of adjacent
    executed-outcome pairs (zero when fewer than two executed runs exist).
    """

    identifier: str
    classification: str
    history: str
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    transitions: int
    flakiness_score: Fraction
    duration_p95_s: float

    @property
    def executed_runs(self) -> int:
        """Runs in which the test passed or failed."""
        return self.passed_runs + self.failed_runs


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked from most to least flaky, then by failed-run count
    (descending), then by identifier.
    """

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unclassified_tests: int

    def class_counts(self) -> dict[str, int]:
        """Number of tests in each classification, including zero counts."""
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping of the report."""
        return {
            "run_count": self.run_count,
            "classification_counts": self.class_counts(),
            "unclassified_tests": self.unclassified_tests,
            "tests": [
                {
                    "rank": rank,
                    "identifier": test.identifier,
                    "classification": test.classification,
                    "history": test.history,
                    "executed_runs": test.executed_runs,
                    "passed_runs": test.passed_runs,
                    "failed_runs": test.failed_runs,
                    "skipped_runs": test.skipped_runs,
                    "pass_rate": f"{test.passed_runs}/{test.executed_runs}",
                    "transitions": test.transitions,
                    "flakiness_score": f"{test.flakiness_score.numerator}/{test.flakiness_score.denominator}",
                    "duration_p95_s": test.duration_p95_s,
                }
                for rank, test in enumerate(self.tests, start=1)
            ],
        }

    def to_json(self) -> str:
        """Return deterministic JSON (sorted keys, two-space indent)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Return a Markdown triage report with a ranked table."""
        lines = [
            "# Flaky-test triage",
            "",
            f"Runs analysed: {self.run_count}. "
            f"Unclassified (skipped in every run): {self.unclassified_tests}.",
            "",
        ]
        if not self.tests:
            lines.append("No classified tests.")
            lines.append("")
            return "\n".join(lines)

        lines.extend(
            [
                "| Rank | Test | Class | Pass rate | Flakiness | Failed runs "
                "| Transitions | p95 (s) | History |",
                "|---:|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for rank, test in enumerate(self.tests, start=1):
            pct = float(test.pass_rate) * 100
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        _md_cell(test.identifier),
                        test.classification,
                        f"{test.passed_runs}/{test.executed_runs} ({pct:.2f}%)",
                        f"{float(test.flakiness_score):.4f}",
                        str(test.failed_runs),
                        str(test.transitions),
                        f"{test.duration_p95_s:.3f}",
                        test.history,
                    ]
                )
                + " |"
            )
        lines.append("")
        return "\n".join(lines)


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(element: ET.Element) -> float:
    raw = element.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time is not a number") from None
    if not math.isfinite(value) or value < 0 or "_" in raw:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_identifier(testcase: ET.Element) -> str:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or _UNNAMED


def _parse_root(document: str | bytes | bytearray) -> ET.Element | None:
    """Parse one document with a DOCTYPE-refusing parser; ``None`` if empty."""
    if isinstance(document, str):
        if not document.strip():
            return None
        data: str | bytes = document
    elif isinstance(document, (bytes, bytearray)):
        if not bytes(document).strip():
            return None
        data = bytes(document)
    else:
        raise TypeError("JUnit document must be str or bytes")

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(data)
        return parser.close()
    except DoctypeRejectedError:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration is rejected"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None


def parse_junit_run(document: str | bytes | bytearray) -> tuple[RunCaseResult, ...]:
    """Parse one JUnit XML report into one result per test identifier.

    Every ``<testcase>`` element is considered regardless of nesting or
    namespace.  A case with a ``<failure>`` or ``<error>`` child failed, one
    with a ``<skipped>`` child was skipped, and any other case passed.  Cases
    sharing an identifier within the run are merged: the worst status wins and
    durations are summed.  Results are sorted by identifier.

    Empty or whitespace-only documents describe an empty run.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        ValueError: if the document contains a DOCTYPE (including UTF-16
            encoded ones), is malformed, or has an invalid ``time`` attribute.
            The message never includes document content.
    """
    root = _parse_root(document)
    if root is None:
        return ()

    merged: dict[str, tuple[str, float]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _case_identifier(element)
        status = _case_status(element)
        duration = _parse_duration(element)
        if identifier in merged:
            previous_status, previous_duration = merged[identifier]
            if _STATUS_PRECEDENCE[previous_status] > _STATUS_PRECEDENCE[status]:
                status = previous_status
            duration += previous_duration
        merged[identifier] = (status, duration)

    return tuple(
        RunCaseResult(identifier=name, status=status, duration_s=duration)
        for name, (status, duration) in sorted(merged.items())
    )


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and all(
        status == PASSED for status in executed[:first_failure]
    ) and all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), in integers
    return ordered[rank - 1]


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness_score, -test.failed_runs, test.identifier)


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate the JUnit XML reports of ordered CI runs.

    ``runs[0]`` is the oldest run and ``runs[-1]`` the most recent.  Each
    entry may be ``str`` or ``bytes``; empty entries describe runs with no
    test cases.

    Raises:
        TypeError: if ``runs`` is not a sequence of ``str`` or ``bytes``.
        ValueError: if any run is malformed or contains a DOCTYPE.  The
            message names the run index and never includes document content.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML documents")

    history: dict[str, list[tuple[str, float]]] = {}
    for index, document in enumerate(runs):
        try:
            results = parse_junit_run(document)
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        for result in results:
            history.setdefault(result.identifier, []).append(
                (result.status, result.duration_s)
            )

    tests: list[TestFlakiness] = []
    unclassified = 0
    for identifier in sorted(history):
        observed = history[identifier]
        executed = [(status, dur) for status, dur in observed if status != SKIPPED]
        if not executed:
            unclassified += 1
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        pairs = len(statuses) - 1
        flakiness = Fraction(transitions, pairs) if pairs > 0 else Fraction(0)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                history="".join(
                    _STATUS_CODES[status] for status, _ in observed
                ),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(observed) - len(executed),
                pass_rate=Fraction(passed, len(statuses)),
                transitions=transitions,
                flakiness_score=flakiness,
                duration_p95_s=_nearest_rank_p95([dur for _, dur in executed]),
            )
        )

    tests.sort(key=_rank_key)
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), unclassified_tests=unclassified
    )

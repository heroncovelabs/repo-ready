"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_runs`` takes JUnit XML documents in CI run order (oldest first) and
classifies every test that produced at least one executed (non-skipped)
outcome as one of:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - the test passed in its first executed run(s) and then
  failed in every later executed run (exactly one pass-to-fail transition);
* ``flaky`` - any other mix of passes and failures.

Tests whose only outcomes are skips are listed separately as ``skipped_only``
and are not classified.  ``error`` children count as failures; a ``skipped``
child is never counted as a pass or a failure.

Per test the report carries exact integer counts, the pass rate and flakiness
score as :class:`fractions.Fraction` values (JSON emits their float value), and
the nearest-rank p95 of the ``time`` attribute over executed outcomes.

JUnit XML is parsed with :mod:`xml.etree.ElementTree` using an
:class:`~xml.etree.ElementTree.XMLParser` whose target refuses DOCTYPE
declarations.  The parser itself reports the DOCTYPE (which is the only place
entities can be declared), so the check does not depend on the encoding: it
also covers UTF-16 documents without a byte order mark, which expat detects on
its own.  Any document that declares a DOCTYPE is rejected fail-closed.
Error messages never echo document content.

Output from :func:`to_json` and :func:`to_markdown` is sorted and therefore
deterministic for a given input.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class DoctypeRejectedError(ValueError):
    """Raised by the XML target when a document declares a DOCTYPE."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE declaration."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element: identifier, status and optional duration."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics for one test identifier."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is sorted by identifier.  ``skipped_only`` lists, sorted, the
    identifiers whose every outcome was a skip.
    """

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _parse_duration(value: str | None) -> float | None:
    """Return a finite, non-negative duration in seconds, else ``None``."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = _FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIPPED
    else:
        status = _PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(testcase.get("time")),
    )


def parse_junit_testcases(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its test cases, in document order.

    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document declares a DOCTYPE (entity payloads are
            refused) or is not well-formed XML.  The message never includes
            document content.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    if not document.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except DoctypeRejectedError:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration is not supported"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _nearest_rank_p95(values: list[float]) -> float | None:
    """Nearest-rank 95th percentile: the ``ceil(0.95 * n)``-th smallest value."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(95 * n / 100), exact integers
    return ordered[rank - 1]


def _classify(outcomes: list[bool]) -> str:
    """Classify a non-empty list of executed outcomes (``True`` = passed)."""
    if all(outcomes):
        return STABLE_PASS
    if not any(outcomes):
        return STABLE_FAIL
    transitions = _transitions(outcomes)
    if transitions == 1 and outcomes[0]:
        return NEWLY_REGRESSED
    return FLAKY


def _transitions(outcomes: list[bool]) -> int:
    return sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in CI run order (oldest first).

    Each run contributes its test cases in document order.  A test absent from
    a run contributes nothing for that run.  Skipped outcomes are excluded from
    pass rates, flakiness and classification.

    Per test:

    * ``pass_rate`` = passed / executed;
    * ``transitions`` = changes between consecutive executed outcomes;
    * ``flakiness`` = transitions / (executed - 1), or 0 with fewer than two
      executed outcomes;
    * ``duration_p95_s`` = nearest-rank p95 of the valid ``time`` attributes of
      executed outcomes (``None`` if there are none).

    Raises:
        TypeError: if ``runs`` is not a sequence of ``str``/``bytes`` documents.
        ValueError: if any document is malformed or declares a DOCTYPE.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML documents")

    outcomes: dict[str, list[bool]] = {}
    skipped: dict[str, int] = {}
    durations: dict[str, list[float]] = {}
    seen: dict[str, int] = {}

    for document in runs:
        for case in parse_junit_testcases(document):
            identifier = case.identifier
            seen[identifier] = seen.get(identifier, 0) + 1
            if case.status == _SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                continue
            outcomes.setdefault(identifier, []).append(case.status == _PASSED)
            if case.duration_s is not None:
                durations.setdefault(identifier, []).append(case.duration_s)

    tests = []
    skipped_only = []
    for identifier in sorted(seen):
        results = outcomes.get(identifier)
        if not results:
            skipped_only.append(identifier)
            continue
        executed = len(results)
        passed = sum(results)
        transitions = _transitions(results)
        flakiness = Fraction(transitions, executed - 1) if executed > 1 else Fraction(0)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(results),
                runs=seen[identifier],
                executed=executed,
                passed=passed,
                failed=executed - passed,
                skipped=skipped.get(identifier, 0),
                transitions=transitions,
                pass_rate=Fraction(passed, executed),
                flakiness=flakiness,
                duration_p95_s=_nearest_rank_p95(durations.get(identifier, [])),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _ranked(report: FlakinessReport) -> list[TestFlakiness]:
    """Tests ordered by flakiness, then failure count, then identifier."""
    return sorted(
        report.tests,
        key=lambda t: (-t.flakiness, -t.failed, t.identifier),
    )


def _test_to_dict(test: TestFlakiness) -> dict[str, Any]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs": test.runs,
        "executed": test.executed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "transitions": test.transitions,
        "pass_rate": float(test.pass_rate),
        "flakiness": float(test.flakiness),
        "duration_p95_s": test.duration_p95_s,
    }


def to_json(report: FlakinessReport) -> str:
    """Serialize ``report`` as deterministic JSON (sorted keys and tests)."""
    payload = {
        "run_count": report.run_count,
        "tests": [_test_to_dict(test) for test in _ranked(report)],
        "skipped_only": sorted(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(_ranked(report), start=1):
        p95 = "" if test.duration_p95_s is None else f"{test.duration_p95_s:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.executed} | {test.passed} | {test.failed} | "
            f"{float(test.pass_rate):.4f} | {float(test.flakiness):.4f} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in sorted(report.skipped_only)]
    return "\n".join(lines) + "\n"

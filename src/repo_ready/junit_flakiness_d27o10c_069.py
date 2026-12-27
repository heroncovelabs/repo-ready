"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run contributes one JUnit XML report.  :func:`parse_junit_xml` turns a
report into :class:`CaseResult` records using :mod:`xml.etree.ElementTree`.
:func:`aggregate_runs` takes the reports of several runs, ordered oldest first,
and classifies every test that was executed at least once as one of:

``stable_pass``
    executed and passed in every run where it was executed.
``stable_fail``
    executed and failed in every run where it was executed.
``newly_regressed``
    passed in one or more earlier runs, then failed in every later run.
``flaky``
    any other mixed history (alternating, recovering, or failing and then
    passing again).

Tests whose every observation was skipped have no pass/fail history, so they
are not classified; they are listed separately as ``skipped_only``.

Entity safety: the parser is driven with an :class:`xml.etree.ElementTree.XMLParser`
whose target refuses every ``<!DOCTYPE>``.  The parser itself reports the
DOCTYPE, so the check does not depend on byte or text sniffing and also covers
encodings that expat detects on its own (for example UTF-16 without a byte
order mark).  Because the refusal happens before any ``<!ENTITY>`` declaration
is processed, no entity is ever defined or expanded.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class DoctypeRejectedError(ValueError):
    """Raised when a JUnit XML payload declares a DOCTYPE (and so possibly entities)."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE event emitted by the parser."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_observed: int
    passes: int
    failures: int
    skips: int
    pass_rate: float
    flakiness: float
    duration_p95: float | None


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Return a non-negative finite duration in seconds; missing or bad values are 0."""
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(value) or value < 0:
        return 0.0
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_xml(payload: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in document order.

    ``payload`` may be ``bytes`` (encoding left to the XML parser, including
    UTF-16 with or without a byte order mark) or ``str`` (encoded as UTF-8).
    Every ``<testcase>`` at any depth is counted; namespaces are ignored.  A
    case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  A report with
    no test cases (for example ``<testsuites/>``) yields an empty tuple.

    Raises:
        TypeError: if ``payload`` is neither ``str`` nor ``bytes``.
        DoctypeRejectedError: if the document declares a DOCTYPE.  This is a
            ``ValueError`` subclass.
        ValueError: if the payload is empty or is not well-formed XML.  Messages
            never include document content.
    """
    if isinstance(payload, str):
        data = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
    else:
        raise TypeError("payload must be str or bytes")
    if not data.strip():
        raise ValueError("JUnit XML payload is empty")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except DoctypeRejectedError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except ValueError:
        raise ValueError("malformed JUnit XML") from None

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status(results: Iterable[CaseResult]) -> dict[str, str]:
    """Collapse one run's results to one status per identifier.

    A test failing anywhere in the run is failed; otherwise it is skipped only
    if every occurrence was skipped; otherwise it passed.
    """
    statuses: dict[str, set[str]] = {}
    for result in results:
        statuses.setdefault(result.identifier, set()).add(result.status)
    collapsed: dict[str, str] = {}
    for identifier, seen in statuses.items():
        if FAILED in seen:
            collapsed[identifier] = FAILED
        elif PASSED in seen:
            collapsed[identifier] = PASSED
        else:
            collapsed[identifier] = SKIPPED
    return collapsed


def _classify(executed: Sequence[str]) -> str:
    """Classify an ordered pass/fail history (oldest first, non-empty)."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    # A clean regression: at least one pass, then only failures to the end.
    first_fail = executed.index(FAILED)
    if first_fail > 0 and all(status == FAILED for status in executed[first_fail:]) and all(
        status == PASSED for status in executed[:first_fail]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> dict[str, Any]:
    """Aggregate ordered CI runs into per-test classifications.

    ``runs`` is ordered oldest first; each run is an iterable of
    :class:`CaseResult` (for example from :func:`parse_junit_xml`).  Returns a
    dict with the run count, the classified tests, the skipped-only identifiers
    and per-classification counts.  Tests are ranked by flakiness (descending),
    then failure count (descending), then identifier (ascending).

    ``pass_rate`` is ``passes / (passes + failures)``; skipped observations are
    excluded from it.  ``flakiness`` is the share of consecutive executed run
    pairs whose outcome changed.  ``duration_p95`` is the nearest-rank 95th
    percentile of durations over executed (non-skipped) observations.
    """
    materialized = [list(run) for run in runs]
    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in materialized:
        for identifier, status in _run_status(run).items():
            statuses.setdefault(identifier, []).append(status)
        for result in run:
            if result.status != SKIPPED:
                durations.setdefault(result.identifier, []).append(result.duration)

    tests: list[TestClassification] = []
    skipped_only: list[str] = []
    for identifier in sorted(statuses):
        observed = statuses[identifier]
        executed = [status for status in observed if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        passes = executed.count(PASSED)
        failures = executed.count(FAILED)
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        flakiness = (
            Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0)
        )
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(executed),
                runs_observed=len(executed),
                passes=passes,
                failures=failures,
                skips=observed.count(SKIPPED),
                pass_rate=float(Fraction(passes, passes + failures)),
                flakiness=float(flakiness),
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.identifier))
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        counts[test.classification] += 1
    return {
        "runs": len(materialized),
        "tests": tests,
        "skipped_only": skipped_only,
        "counts": counts,
    }


def report_to_json(report: dict[str, Any]) -> str:
    """Render an :func:`aggregate_runs` result as deterministic JSON (sorted keys)."""
    payload = {
        "runs": report["runs"],
        "counts": report["counts"],
        "skipped_only": list(report["skipped_only"]),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_observed": test.runs_observed,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": test.pass_rate,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for test in report["tests"]
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: dict[str, Any]) -> str:
    """Render an :func:`aggregate_runs` result as a Markdown triage table.

    Rows follow the report order: flakiness, then failure count, then identifier.
    """
    lines = [
        f"# Flaky test triage ({report['runs']} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passes | Failures | Skips "
        "| Pass rate | Flakiness | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report["tests"], start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.runs_observed} | {test.passes} | {test.failures} | {test.skips} "
            f"| {test.pass_rate:.4f} | {test.flakiness:.4f} | {p95} |"
        )
    if report["skipped_only"]:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report["skipped_only"]]
    return "\n".join(lines) + "\n"

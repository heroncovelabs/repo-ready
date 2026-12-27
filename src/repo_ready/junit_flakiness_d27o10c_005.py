"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML report into per-test results using
the stdlib :mod:`xml.etree.ElementTree`.  Documents containing a DOCTYPE are
rejected fail-closed by the parser itself: the XML parser is driven with a
``TreeBuilder`` whose ``doctype()`` hook raises.  Expat reports a DOCTYPE
regardless of the byte encoding (UTF-8, UTF-16 with or without a byte order
mark) or of the text form, so no text- or byte-level sniffing is needed and
no entity can be declared or expanded.

:func:`classify_runs` aggregates ordered CI runs and classifies every test as

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - the executed history is passes followed by failures
  (a single pass-to-fail transition that is still failing at the end);
* ``flaky``            - any other mixed history, including a recovery from
  failure to pass and any history that changes outcome more than once.

Tests that were only ever skipped have no executed outcome and are listed as
``not_run`` instead of being classified.  Pass rates count executed runs only.

:func:`render_json` and :func:`render_markdown` emit deterministic output
ranked by flakiness, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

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


class _DoctypeRejected(Exception):
    """Raised from the parser hook when a DOCTYPE is encountered."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser hook
        raise _DoctypeRejected


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run.

    ``duration`` is the reported ``time`` attribute in seconds, or ``None``
    when the report does not carry one.
    """

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestClassification:
    """Aggregated multi-run history for one test identifier."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    run_count: int
    tests: tuple[TestClassification, ...]
    not_run: tuple[str, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero counts."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def parse_junit_xml(source: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results in report order.

    Every ``<testcase>`` in the document is read whatever its nesting and
    namespace.  A case with a ``<failure>`` or ``<error>`` child is failed, one
    with a ``<skipped>`` child is skipped, otherwise it passed.  If the same
    identifier occurs more than once in a report, it is failed when any
    occurrence failed, else passed when any passed, else skipped; durations are
    summed.  Free text (messages, captured output) is discarded.

    Raises:
        TypeError: if ``source`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE or is not well-formed.
            The message never includes document content.
    """
    if not isinstance(source, (str, bytes)):
        raise TypeError("source must be str or bytes")

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(source)
        root = parser.close()
    except _DoctypeRejected:
        raise ValueError("JUnit XML with a DOCTYPE declaration is refused") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return _merge_within_run(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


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
    return CaseResult(identifier, status, _duration(testcase.get("time")))


def _duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _merge_within_run(results: Iterable[CaseResult]) -> list[CaseResult]:
    """Collapse repeated identifiers inside one run, keeping first-seen order."""
    order: list[str] = []
    merged: dict[str, list] = {}
    for result in results:
        if result.identifier not in merged:
            order.append(result.identifier)
            merged[result.identifier] = [[], None]
        entry = merged[result.identifier]
        entry[0].append(result.status)
        if result.duration is not None:
            entry[1] = (entry[1] or 0.0) + result.duration

    out: list[CaseResult] = []
    for identifier in order:
        statuses, duration = merged[identifier]
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        out.append(CaseResult(identifier, status, duration))
    return out


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(history: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == PASSED for status in history):
        return STABLE_PASS
    if all(status == FAILED for status in history):
        return STABLE_FAIL
    first_fail = history.index(FAILED)
    if all(s == PASSED for s in history[:first_fail]) and all(
        s == FAILED for s in history[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify tests across ordered CI runs (oldest first).

    ``runs`` holds one sequence of :class:`CaseResult` per run, as returned by
    :func:`parse_junit_xml`.  A test missing from a run contributes nothing for
    that run.  A skipped outcome is recorded but neither passes nor fails.
    """
    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    seen_in: dict[str, int] = {}

    for run in runs:
        for result in _merge_within_run(run):
            identifier = result.identifier
            seen_in[identifier] = seen_in.get(identifier, 0) + 1
            histories.setdefault(identifier, [])
            durations.setdefault(identifier, [])
            skipped.setdefault(identifier, 0)
            if result.status == SKIPPED:
                skipped[identifier] += 1
            else:
                histories[identifier].append(result.status)
            if result.duration is not None and result.status != SKIPPED:
                durations[identifier].append(result.duration)

    tests: list[TestClassification] = []
    not_run: list[str] = []
    for identifier in sorted(histories):
        history = histories[identifier]
        if not history:
            not_run.append(identifier)
            continue
        executed = len(history)
        passed = history.count(PASSED)
        failed = history.count(FAILED)
        flips = sum(1 for a, b in zip(history, history[1:]) if a != b)
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(history),
                runs=seen_in[identifier],
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=skipped[identifier],
                pass_rate=passed / executed,
                flip_rate=flips / (executed - 1) if executed > 1 else 0.0,
                duration_p95=_p95(durations[identifier]),
                history=tuple(history),
            )
        )

    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), not_run=tuple(not_run)
    )


def _test_dict(test: TestClassification) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs": test.runs,
        "executed": test.executed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "pass_rate": test.pass_rate,
        "flip_rate": test.flip_rate,
        "duration_p95": test.duration_p95,
        "history": list(test.history),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [_test_dict(test) for test in report.tests],
        "not_run": list(report.not_run),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Passed/Executed | "
        "Failed | Flip rate | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} | "
            f"{test.pass_rate:.4f} | {test.passed}/{test.executed} | "
            f"{test.failed} | {test.flip_rate:.4f} | {p95} |"
        )
    if report.not_run:
        lines += ["", "Not run (skipped in every run):", ""]
        lines += [f"- {_cell(identifier)}" for identifier in report.not_run]
    return "\n".join(lines) + "\n"

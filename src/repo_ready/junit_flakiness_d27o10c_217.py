"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML document.  :func:`analyze_runs` takes the runs in
their chronological order and, for every test identifier, aggregates the
outcomes into exact counts, a pass rate and a p95 duration.  Each test is then
classified as one of:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the executed history is passes followed by failures (at least one of each,
    no pass after the first failure).
``flaky``
    any other mixed history, i.e. the outcome changed more than once or
    recovered after failing.

Skipped and absent runs are not executed and are excluded from the pass rate,
the classification and the duration statistics.  Tests that were only ever
skipped or absent have no executed outcome and are reported only in the
summary counter ``never_executed``.

JUnit XML is parsed with :mod:`xml.etree.ElementTree` through an
:class:`~xml.etree.ElementTree.XMLParser` whose target rejects the DOCTYPE
callback.  The parser itself reports DOCTYPE declarations, so the check does not
depend on the byte encoding (UTF-8, UTF-16 with or without byte order mark,
...) or on any text search.  Any DOCTYPE, and therefore any entity declaration,
is refused fail-closed.  Error messages never include document content.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_P95 = 0.95


class _DoctypeRejectingBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser callback
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class TestOutcome:
    """Outcome of one test identifier within one run.

    ``status`` is ``passed``, ``failed`` or ``skipped``; ``duration`` is the
    ``time`` attribute in seconds, or ``None`` when absent.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history and classification of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    flips: int
    flakiness: float
    pass_rate: float
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "flakiness": self.flakiness,
            "pass_rate": self.pass_rate,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` holds the classified tests ranked by flakiness (descending), then
    failure count (descending), then identifier (ascending).
    """

    __test__ = False  # not a pytest test class

    runs: int
    never_executed: int
    tests: tuple[TestTriage, ...]

    def counts(self) -> dict[str, int]:
        """Number of classified tests per classification."""
        counts = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            counts[test.classification] += 1
        return counts


# --------------------------------------------------------------------------
# JUnit XML parsing
# --------------------------------------------------------------------------


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_outcome(element: ET.Element) -> TestOutcome:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = _FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIPPED
    else:
        status = _PASSED
    return TestOutcome(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_outcomes(document: bytes | str) -> tuple[TestOutcome, ...]:
    """Return the outcome of every ``<testcase>`` in one JUnit XML document.

    Namespaces and nesting under ``<testsuites>``/``<testsuite>`` are ignored.
    Empty or whitespace-only input yields no outcomes.

    Raises:
        TypeError: if ``document`` is neither ``bytes`` nor ``str``.
        ValueError: if the document contains a DOCTYPE (and so any entity
            declaration), is not well-formed XML, or has an invalid ``time``
            attribute.  The message never includes document content.
    """
    if isinstance(document, str):
        text = document.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
        if not text.strip():
            return ()
        payload: bytes | str = text
    elif isinstance(document, (bytes, bytearray)):
        if not bytes(document).strip():
            return ()
        payload = bytes(document)
    else:
        raise TypeError("document must be bytes or str")

    parser = ET.XMLParser(target=_DoctypeRejectingBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _testcase_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


# --------------------------------------------------------------------------
# Aggregation and classification
# --------------------------------------------------------------------------


def _run_status(outcomes: Iterable[TestOutcome]) -> str:
    """Collapse duplicate identifiers within one run: failed > passed > skipped."""
    statuses = {outcome.status for outcome in outcomes}
    if _FAILED in statuses:
        return _FAILED
    if _PASSED in statuses:
        return _PASSED
    return _SKIPPED


def _classify(executed: Sequence[str]) -> str:
    """Classify an executed history (``passed``/``failed`` in run order)."""
    if all(status == _PASSED for status in executed):
        return STABLE_PASS
    if all(status == _FAILED for status in executed):
        return STABLE_FAIL
    first_fail = executed.index(_FAILED)
    passes_then_fails = (
        first_fail > 0
        and _PASSED not in executed[first_fail:]
    )
    return NEWLY_REGRESSED if passes_then_fails else FLAKY


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(_P95 * len(ordered))
    return ordered[rank - 1]


def analyze_runs(runs: Iterable[bytes | str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs and classify every executed test.

    ``runs`` must be ordered oldest first.  Each element is one JUnit XML
    document.  A test absent from a run, or skipped in it, does not count as
    executed in that run.

    Raises:
        ValueError: if any document is rejected by :func:`parse_junit_outcomes`.
    """
    # identifier -> executed statuses in run order, with durations
    executed_history: dict[str, list[tuple[str, list[float]]]] = {}
    skipped_runs: dict[str, int] = {}
    run_count = 0
    for document in runs:
        run_count += 1
        per_run: dict[str, list[TestOutcome]] = {}
        for outcome in parse_junit_outcomes(document):
            per_run.setdefault(outcome.identifier, []).append(outcome)
        for identifier, outcomes in per_run.items():
            status = _run_status(outcomes)
            if status == _SKIPPED:
                skipped_runs[identifier] = skipped_runs.get(identifier, 0) + 1
                continue
            durations = [o.duration for o in outcomes if o.duration is not None]
            executed_history.setdefault(identifier, []).append((status, durations))

    tests: list[TestTriage] = []
    never_executed = 0
    for identifier in sorted(set(executed_history) | set(skipped_runs)):
        history = executed_history.get(identifier, [])
        if not history:
            never_executed += 1
            continue
        statuses = [status for status, _ in history]
        passed = statuses.count(_PASSED)
        failed = statuses.count(_FAILED)
        executed = passed + failed
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = flips / (executed - 1) if executed > 1 else 0.0
        durations = [d for _, ds in history for d in ds]
        tests.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(statuses),
                runs=run_count,
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=skipped_runs.get(identifier, 0),
                flips=flips,
                flakiness=flakiness,
                pass_rate=passed / executed,
                duration_p95=_p95(durations),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        runs=run_count, never_executed=never_executed, tests=tuple(tests)
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, stable order)."""
    payload: Mapping[str, object] = {
        "runs": report.runs,
        "never_executed": report.never_executed,
        "counts": report.counts(),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Passed | Failed | Skipped | "
        "Pass rate | Flips | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    _cell(test.identifier),
                    test.classification,
                    f"{test.passed}/{test.executed}",
                    str(test.failed),
                    str(test.skipped),
                    f"{test.pass_rate:.2%}",
                    str(test.flips),
                    f"{test.flakiness:.2%}",
                    p95,
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(f"Never executed (only skipped or absent): {report.never_executed}")
    return "\n".join(lines) + "\n"

"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the outcome of every test in every run is collected and classified as:

* ``stable_pass``      -- ran at least once and never failed.
* ``stable_fail``      -- failed in every run in which it ran.
* ``flaky``            -- both passed and failed across the observed runs.
* ``newly_regressed``  -- passed in every run before the latest one and failed
  in the latest run (a clean history followed by a failure).

Skipped outcomes are not evidence either way: a test whose only outcomes are
skips is reported as ``stable_pass`` only when it never failed, and it is
excluded from pass-rate denominators.  Pass rate is ``passed / (passed +
failed)`` rounded to 4 decimals, or ``None`` when no run executed the test.

XML is parsed with :mod:`xml.etree.ElementTree`.  Documents with a DOCTYPE
declaration are rejected before parsing (fail-closed), so no entities are
defined or expanded.  Durations are read from the ``time`` attribute.

Outputs are deterministic: tests are sorted by identifier and ranked by a
fixed key; JSON uses sorted keys.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

PASS = "passed"
FAIL = "failed"
SKIP = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RunCase:
    """One test case outcome in one run.

    ``duration`` is in seconds (``0.0`` when the report gives no time).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test identifier across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float
    failure_count: int


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; missing means ``0.0``.

    Raises:
        ValueError: if the value is not a finite, non-negative number.
    """
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be finite and non-negative: {raw!r}")
    return value


def _case_from_element(testcase: ET.Element) -> RunCase:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = SKIP
    else:
        status = PASS
    return RunCase(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML report into its test case outcomes, in report order.

    Every ``<testcase>`` element is counted regardless of nesting; namespaces
    are ignored.  A case with a ``<failure>`` or ``<error>`` child fails, one
    with a ``<skipped>`` child is skipped, any other case passes.  Empty or
    whitespace-only input, or a document with no test cases, yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE (entities are never
            expanded), is malformed, or has an invalid ``time`` attribute.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``values``.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values, so for
    ``n`` values the result is an actual observed value.  Empty input gives
    ``0.0``.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a test from its non-skipped outcomes in chronological order.

    Callers guarantee at least one entry.  Tests with only skips are stable.
    """
    executed = [status for status in outcomes if status != SKIP]
    if not executed:
        return STABLE_PASS
    if all(status == PASS for status in executed):
        return STABLE_PASS
    if all(status == FAIL for status in executed):
        return STABLE_FAIL
    if executed[-1] == FAIL and all(status == PASS for status in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Sequence[RunCase]]) -> tuple[TestStats, ...]:
    """Aggregate ordered CI runs into per-test statistics.

    ``runs`` is oldest first.  A test absent from a run contributes nothing to
    that run.  ``pass_rate`` is ``passed / (passed + failed)`` rounded to four
    decimals, or ``None`` if the test never executed (only skips).
    ``duration_p95`` is computed over the durations of all recorded outcomes.

    Results are sorted by identifier.

    Raises:
        TypeError: if ``runs`` is not a sequence of sequences of RunCase.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of run case sequences")
    history: dict[str, list[RunCase]] = {}
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of RunCase")
        for case in run:
            if not isinstance(case, RunCase):
                raise TypeError("each run must contain only RunCase values")
            history.setdefault(case.identifier, []).append(case)

    stats: list[TestStats] = []
    for identifier in sorted(history):
        cases = history[identifier]
        statuses = [case.status for case in cases]
        passed = statuses.count(PASS)
        failed = statuses.count(FAIL)
        skipped = statuses.count(SKIP)
        executed = passed + failed
        stats.append(
            TestStats(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(cases),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=round(passed / executed, 4) if executed else None,
                duration_p95=p95([case.duration for case in cases]),
                failure_count=failed,
            )
        )
    return tuple(stats)


def flakiness_score(stats: TestStats) -> float:
    """Return ``min(passed, failed) / (passed + failed)``, rounded to 4 places.

    ``0.0`` for stable tests (always passing or always failing) and for tests
    that never executed; ``0.5`` for an even split between passes and failures.
    """
    executed = stats.passed + stats.failed
    if executed == 0:
        return 0.0
    return round(min(stats.passed, stats.failed) / executed, 4)


def rank_tests(stats: Iterable[TestStats]) -> tuple[TestStats, ...]:
    """Rank tests for triage: most flaky first, then most failures, then id.

    Sort key is ``(-flakiness_score, -failure_count, identifier)`` so the
    order is fully deterministic.
    """
    return tuple(
        sorted(
            stats,
            key=lambda s: (-flakiness_score(s), -s.failure_count, s.identifier),
        )
    )


def _stats_dict(stats: TestStats) -> dict[str, object]:
    """Return the JSON-ready mapping for one test."""
    return {
        "identifier": stats.identifier,
        "classification": stats.classification,
        "runs": stats.runs,
        "passed": stats.passed,
        "failed": stats.failed,
        "skipped": stats.skipped,
        "pass_rate": stats.pass_rate,
        "duration_p95": stats.duration_p95,
        "failure_count": stats.failure_count,
        "flakiness": flakiness_score(stats),
    }


def to_json(stats: Iterable[TestStats]) -> str:
    """Serialize ranked statistics to deterministic, sorted-key JSON.

    The output is a list in :func:`rank_tests` order.
    """
    ranked = rank_tests(stats)
    return json.dumps(
        [_stats_dict(item) for item in ranked], sort_keys=True, indent=2
    ) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(stats: Iterable[TestStats]) -> str:
    """Render a Markdown triage table ranked as in :func:`rank_tests`.

    An empty input yields the header with no rows.
    """
    lines = [
        "| Rank | Test | Classification | Runs | Failures | Pass rate | "
        "Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(rank_tests(stats), start=1):
        pass_rate = "n/a" if item.pass_rate is None else f"{item.pass_rate:.4f}"
        lines.append(
            f"| {rank} | {_md_cell(item.identifier)} | {item.classification} | "
            f"{item.runs} | {item.failure_count} | {pass_rate} | "
            f"{flakiness_score(item):.4f} | {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def analyze_runs(
    xml_reports: Sequence[str], *, names: Mapping[int, str] | None = None
) -> tuple[TestStats, ...]:
    """Parse ordered JUnit XML reports (oldest first) and aggregate them.

    Raises:
        TypeError: if ``xml_reports`` is not a sequence of strings.
        ValueError: if it is empty, or any report is rejected by
            :func:`parse_junit_run`.
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of str")
    if not xml_reports:
        raise ValueError("at least one JUnit XML report is required")
    runs = []
    for index, report in enumerate(xml_reports):
        if not isinstance(report, str):
            raise TypeError("xml_reports must be a sequence of str")
        try:
            runs.append(parse_junit_run(report))
        except ValueError as exc:
            label = (names or {}).get(index, f"run {index + 1}")
            raise ValueError(f"{label}: {exc}") from None
    return aggregate_runs(runs)

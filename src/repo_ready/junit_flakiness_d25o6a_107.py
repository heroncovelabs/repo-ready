"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
for every test identifier the outcomes across those runs are aggregated and the
test is classified as one of:

* ``stable_pass``      - every observed run passed (or only passed/skipped and
  never failed).
* ``stable_fail``      - the test failed in every run in which it executed.
* ``flaky``            - the test both passed and failed across runs.
* ``newly_regressed``  - the test passed in every earlier run in which it ran
  and failed in the most recent run in which it ran.

Tests that only ever ran as skipped are classified as ``stable_pass`` with a
pass rate of ``None`` (no executed runs).  The pass rate is
``passed / (passed + failed)`` over executed runs, rounded to four decimals.
Duration p95 uses the nearest-rank method over the recorded case times.

XML parsing reuses the rules of :mod:`repo_ready.junit_parser` for outcome
classification, but adds the ``time`` attribute and rejects DOCTYPE payloads
before any parsing takes place.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseRecord:
    """One test case observed in one run.

    ``duration`` is the JUnit ``time`` attribute in seconds (``0.0`` when the
    attribute is missing).
    """

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class RunReport:
    """All case records of one CI run, in report order."""

    label: str
    cases: tuple[CaseRecord, ...]


@dataclass(frozen=True)
class TestHistory:
    """Aggregated classification of one test identifier across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_observed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float
    failure_count: int


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Return a non-negative finite duration, ``0.0`` when absent."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and >= 0")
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
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def parse_run_xml(label: str, xml_text: str) -> RunReport:
    """Parse one JUnit XML report into a :class:`RunReport`.

    Outcome classification follows :func:`repo_ready.junit_parser.parse_junit_xml`.
    Entity and DOCTYPE payloads are rejected before parsing.

    Raises:
        TypeError: if ``label`` or ``xml_text`` is not a string.
        ValueError: if ``label`` is empty, the document declares a DOCTYPE,
            the XML is malformed, or a ``time`` attribute is not a finite
            non-negative number.  Messages never include document content.
    """
    if not isinstance(label, str):
        raise TypeError("label must be a str")
    if not label.strip():
        raise ValueError("label must not be empty")
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")

    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return RunReport(label=label, cases=())
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")

    # Validate well-formedness (and reuse the junit_parser error messages).
    parse_junit_xml(text)
    root = ET.fromstring(text)

    cases: list[CaseRecord] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        cases.append(
            CaseRecord(
                identifier=_case_identifier(element),
                status=_case_status(element),
                duration=_parse_duration(element.get("time")),
            )
        )
    return RunReport(label=label, cases=tuple(cases))


# ---------------------------------------------------------------------------
# Aggregation and classification
# ---------------------------------------------------------------------------


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``.

    The rank is ``ceil(0.95 * n)`` (1-based) over the sorted values, so for
    20 values the result is the 19th smallest.  An empty sequence yields
    ``0.0``.

    Raises:
        TypeError: if ``durations`` is a string or contains a non-number.
        ValueError: if a value is negative or not finite.
    """
    if isinstance(durations, (str, bytes)):
        raise TypeError("durations must be a sequence of numbers")
    values: list[float] = []
    for value in durations:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("durations must contain only numbers")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("durations must be finite and >= 0")
        values.append(number)
    if not values:
        return 0.0
    values.sort()
    rank = math.ceil(0.95 * len(values))
    return values[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the ordered statuses of one test across runs.

    ``statuses`` holds one entry per run in which the test was present, in
    chronological order.  Skipped entries do not count as executions.
    """
    executed = [status for status in statuses if status != SKIPPED]
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    # Mixed outcomes: a regression means every earlier execution passed and
    # the most recent execution failed.
    earlier, latest = executed[:-1], executed[-1]
    if latest == FAILED and all(status == PASSED for status in earlier):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[RunReport]) -> tuple[TestHistory, ...]:
    """Aggregate ordered CI runs into one :class:`TestHistory` per test.

    ``runs`` must be in chronological order (oldest first); the order decides
    the ``newly_regressed`` classification.  A test absent from a run is not
    counted for that run.  Results are sorted by flakiness (highest first),
    then failure count (highest first), then identifier.

    Pass rate is ``passed / (passed + failed)`` rounded to four decimals, or
    ``None`` when the test never executed (only skipped).  Flakiness is
    ``1 - pass_rate`` (``0.0`` when there is no pass rate).

    An empty ``runs`` sequence yields an empty tuple.

    Raises:
        TypeError: if ``runs`` is a string or contains a non-:class:`RunReport`.
    """
    if isinstance(runs, (str, bytes)):
        raise TypeError("runs must be a sequence of RunReport")
    run_list = list(runs)
    for run in run_list:
        if not isinstance(run, RunReport):
            raise TypeError("runs must contain only RunReport instances")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in run_list:
        for case in run.cases:
            statuses.setdefault(case.identifier, []).append(case.status)
            durations.setdefault(case.identifier, []).append(case.duration)

    histories: list[TestHistory] = []
    for identifier in statuses:
        seq = statuses[identifier]
        passed = seq.count(PASSED)
        failed = seq.count(FAILED)
        skipped = seq.count(SKIPPED)
        executed = passed + failed
        pass_rate = round(passed / executed, 4) if executed else None
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(seq),
                runs_observed=len(seq),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=pass_rate,
                duration_p95=duration_p95(durations[identifier]),
                failure_count=failed,
            )
        )

    def _flakiness(history: TestHistory) -> float:
        return 0.0 if history.pass_rate is None else 1 - history.pass_rate

    histories.sort(
        key=lambda h: (-_flakiness(h), -h.failure_count, h.identifier)
    )
    return tuple(histories)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _history_dict(history: TestHistory) -> dict[str, object]:
    return {
        "identifier": history.identifier,
        "classification": history.classification,
        "runs_observed": history.runs_observed,
        "passed": history.passed,
        "failed": history.failed,
        "skipped": history.skipped,
        "pass_rate": history.pass_rate,
        "duration_p95": history.duration_p95,
        "failure_count": history.failure_count,
    }


def render_json(histories: Sequence[TestHistory]) -> str:
    """Render histories as deterministic JSON (sorted keys, two-space indent).

    Raises:
        TypeError: if an element is not a :class:`TestHistory`.
    """
    items = list(histories)
    for item in items:
        if not isinstance(item, TestHistory):
            raise TypeError("histories must contain only TestHistory instances")
    payload = {
        "tests": [_history_dict(item) for item in items],
        "summary": {
            name: sum(1 for item in items if item.classification == name)
            for name in CLASSIFICATIONS
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(histories: Sequence[TestHistory]) -> str:
    """Render histories as a Markdown triage table.

    Rows keep the order given (``aggregate_runs`` ranks them by flakiness and
    failure count).  Pipes in identifiers are escaped.

    Raises:
        TypeError: if an element is not a :class:`TestHistory`.
    """
    items = list(histories)
    for item in items:
        if not isinstance(item, TestHistory):
            raise TypeError("histories must contain only TestHistory instances")
    lines = [
        "| Test | Classification | Runs | Pass rate | Failures | Duration p95 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in items:
        rate = "n/a" if item.pass_rate is None else f"{item.pass_rate:.4f}"
        lines.append(
            f"| {_md_cell(item.identifier)} | {item.classification} | "
            f"{item.runs_observed} | {rate} | {item.failure_count} | "
            f"{item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"


def analyze_runs(labelled_xml: Iterable[tuple[str, str]]) -> tuple[TestHistory, ...]:
    """Parse ``(label, xml_text)`` pairs in run order and aggregate them.

    Raises:
        TypeError: if the iterable does not yield 2-tuples of strings.
        ValueError: as raised by :func:`parse_run_xml`.
    """
    runs: list[RunReport] = []
    for pair in labelled_xml:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each run must be a (label, xml_text) tuple")
        runs.append(parse_run_xml(pair[0], pair[1]))
    return aggregate_runs(runs)

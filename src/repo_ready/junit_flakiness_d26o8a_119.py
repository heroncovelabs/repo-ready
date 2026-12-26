"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each JUnit XML document is one CI run.  :func:`analyze_runs` takes the
documents in chronological order, aggregates the outcome of every test across
the runs and classifies it as one of:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - every executed run before the last one passed and the
  last executed run failed;
* ``flaky`` - executed runs disagree in any other way.

Tests that were skipped in every run are listed as unclassified because they
were never executed.  Skipped runs never count towards pass rates.

XML is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no entities are
defined or expanded.  Failure messages and captured output are dropped so
secrets printed by tests do not leak into reports or error messages.

Pass rate is ``passed / (passed + failed)`` rounded to four decimal places
(``None`` when the test was never executed).  Flakiness is
``2 * min(pass_rate, 1 - pass_rate)`` in ``[0, 1]``: zero for stable tests and
one for a test that passes exactly half of the time.  Duration p95 uses the
nearest-rank method over the durations of executed runs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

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
class CaseRecord:
    """One test case from one run: normalized status and duration in seconds."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across the ordered runs it appeared in.

    ``classification`` is ``None`` when the test was skipped in every run it
    appeared in.  ``pass_rate`` and ``duration_p95`` are ``None`` in that case
    too.
    """

    identifier: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flakiness: float
    duration_p95: float | None
    classification: str | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered series of CI runs."""

    runs: int
    histories: tuple[TestHistory, ...]

    def identifiers_with(self, classification: str) -> tuple[str, ...]:
        """Return the sorted identifiers classified as ``classification``."""
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"unknown classification: {classification!r}")
        return tuple(
            history.identifier
            for history in self.histories
            if history.classification == classification
        )

    @property
    def unclassified(self) -> tuple[str, ...]:
        """Sorted identifiers skipped in every run, so never executed."""
        return tuple(
            history.identifier
            for history in self.histories
            if history.classification is None
        )


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` (or the non-empty part) or ``<unnamed>``."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _duration(testcase: ET.Element, identifier: str) -> float:
    """Return the ``time`` attribute in seconds; missing means ``0.0``."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"time attribute must be a finite non-negative number "
                         f"for test {identifier!r}")
    return value


def _status(testcase: ET.Element) -> str:
    """Classify one ``<testcase>`` element by its children."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_junit_run(xml_text: str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML document into its test case records.

    Every ``<testcase>`` element is read whatever its nesting; XML namespaces
    are ignored.  A case with ``<failure>``/``<error>`` is failed, one with
    ``<skipped>`` is skipped, otherwise passed.  The ``time`` attribute gives
    the duration in seconds (missing means ``0.0``).  Empty or whitespace-only
    input yields no records.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE, is not well-formed, or has
            a ``time`` attribute that is not a finite non-negative number.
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

    records = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _identifier(element)
        records.append(
            CaseRecord(
                identifier=identifier,
                status=_status(element),
                duration=_duration(element, identifier),
            )
        )
    return tuple(records)


def _run_outcomes(records: Sequence[CaseRecord]) -> dict[str, CaseRecord]:
    """Collapse one run's records to one record per identifier.

    A failure anywhere wins, then a pass, then a skip; the duration is the
    longest one seen for that identifier in the run.
    """
    rank = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    collapsed: dict[str, CaseRecord] = {}
    for record in records:
        previous = collapsed.get(record.identifier)
        if previous is None:
            collapsed[record.identifier] = record
            continue
        status = max(previous.status, record.status, key=rank.__getitem__)
        duration = max(previous.duration, record.duration)
        collapsed[record.identifier] = CaseRecord(record.identifier, status, duration)
    return collapsed


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str | None:
    """Classify the executed-run statuses of one test in run order."""
    executed = [status for status in statuses if status != SKIPPED]
    if not executed:
        return None
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    if len(executed) >= 2 and executed[-1] == FAILED and all(
        status == PASSED for status in executed[:-1]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _history(identifier: str, observed: Sequence[CaseRecord]) -> TestHistory:
    """Build the history of one test from its per-run records."""
    statuses = [record.status for record in observed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    skipped = statuses.count(SKIPPED)
    executed = passed + failed
    if executed:
        pass_rate: float | None = round(passed / executed, 4)
        flakiness = round(2 * min(passed, failed) / executed, 4)
    else:
        pass_rate = None
        flakiness = 0.0
    durations = [
        record.duration for record in observed if record.status != SKIPPED
    ]
    return TestHistory(
        identifier=identifier,
        runs=len(observed),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        flakiness=flakiness,
        duration_p95=_nearest_rank_p95(durations),
        classification=_classify(statuses),
    )


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in chronological order.

    Args:
        xml_documents: one JUnit XML text per CI run, oldest first.

    Returns:
        A :class:`FlakinessReport` whose histories are sorted by identifier.

    Raises:
        TypeError: if ``xml_documents`` is a string or not a sequence of
            strings.
        ValueError: if no runs are given, or any document is invalid (see
            :func:`parse_junit_run`).
    """
    if isinstance(xml_documents, (str, bytes)) or not isinstance(
        xml_documents, Sequence
    ):
        raise TypeError("xml_documents must be a sequence of str")
    if not all(isinstance(document, str) for document in xml_documents):
        raise TypeError("xml_documents must be a sequence of str")
    if not xml_documents:
        raise ValueError("at least one run is required")

    per_test: dict[str, list[CaseRecord]] = {}
    for document in xml_documents:
        for identifier, record in _run_outcomes(parse_junit_run(document)).items():
            per_test.setdefault(identifier, []).append(record)

    histories = tuple(
        _history(identifier, per_test[identifier]) for identifier in sorted(per_test)
    )
    return FlakinessReport(runs=len(xml_documents), histories=histories)


def _ranked(report: FlakinessReport) -> list[TestHistory]:
    """Executed tests ranked by flakiness, then failure count, then name."""
    executed = [h for h in report.histories if h.classification is not None]
    return sorted(
        executed, key=lambda h: (-h.flakiness, -h.failed, h.identifier)
    )


def report_to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-serialisable dict with deterministic ordering."""
    return {
        "runs": report.runs,
        "classifications": {
            name: list(report.identifiers_with(name)) for name in CLASSIFICATIONS
        },
        "unclassified": list(report.unclassified),
        "tests": [
            {
                "identifier": h.identifier,
                "runs": h.runs,
                "passed": h.passed,
                "failed": h.failed,
                "skipped": h.skipped,
                "pass_rate": h.pass_rate,
                "flakiness": h.flakiness,
                "duration_p95": h.duration_p95,
                "classification": h.classification,
            }
            for h in report.histories
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialise the report as sorted, indented JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _cell(value: object) -> str:
    """Render one Markdown table cell, escaping pipes and newlines."""
    if value is None:
        return "n/a"
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table of executed tests, most flaky first."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness "
        "| Failures | Runs | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, h in enumerate(_ranked(report), start=1):
        lines.append(
            "| "
            + " | ".join(
                _cell(v)
                for v in (
                    rank,
                    h.identifier,
                    h.classification,
                    h.pass_rate,
                    h.flakiness,
                    h.failed,
                    h.runs,
                    h.duration_p95,
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"

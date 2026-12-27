"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_runs`` takes an *ordered* sequence of CI runs, each one a JUnit XML
report (``str`` or ``bytes``), and classifies every test identifier as:

- ``stable_pass``: executed in at least one run and never failed;
- ``stable_fail``: executed and never passed;
- ``newly_regressed``: passed in earlier runs, failed in the latest executed
  run, and the outcome changed exactly once (a single pass-to-fail step);
- ``flaky``: executed with both outcomes, and not a single clean regression.

Tests that were only ever skipped (or absent) have no executed outcome and are
listed separately as unclassified.

Per run, a test identifier is ``failed`` if any of its ``<testcase>`` elements
failed or errored, otherwise ``passed`` if any passed, otherwise ``skipped``.
Skipped runs do not count toward pass rates or transitions.

XML is parsed with :mod:`xml.etree.ElementTree` through an ``XMLParser`` whose
target refuses ``DOCTYPE`` declarations inside the parser itself. Entities can
only be declared in a DOCTYPE, so refusing it fail-closed rejects every entity
payload, whatever the encoding (UTF-8, UTF-16 with or without a byte order
mark) and whether the input was bytes or text.

Output is deterministic: :func:`to_json` emits sorted keys and
:func:`to_markdown` emits a triage table, both ranked by flip rate, then failure
count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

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


class _DoctypeRefused(Exception):
    """Raised from the parser target when a DOCTYPE declaration is seen."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser itself refuse DOCTYPE."""

    def doctype(self, name, pubid, system) -> None:  # noqa: D401 - parser hook
        raise _DoctypeRefused


@dataclass(frozen=True)
class TestOutcome:
    """Normalized outcome of one test identifier within one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    durations_s: tuple[float, ...]


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    p95_duration_s: float | None
    rank: int


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unclassified: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero counts."""
        return {c: sum(t.classification == c for t in self.tests) for c in CLASSIFICATIONS}


def parse_junit_outcomes(report: str | bytes) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into per-identifier outcomes.

    Empty or whitespace-only input is an empty suite and yields no outcomes.

    Raises:
        TypeError: if ``report`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (and so any entity
            declaration) or is not well-formed XML. The message carries no
            document content.
    """
    if not isinstance(report, (str, bytes)):
        raise TypeError("JUnit report must be str or bytes")
    if not report.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(report)
        root = parser.close()
    except _DoctypeRefused:
        raise ValueError("JUnit XML with a DOCTYPE declaration is refused") from None
    except ET.ParseError:
        raise ValueError("malformed JUnit XML") from None

    grouped: dict[str, list[tuple[str, float | None]]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _identifier(element)
        status = _case_status(element)
        grouped.setdefault(identifier, []).append((status, _duration(element)))

    outcomes = []
    for identifier in sorted(grouped):
        entries = grouped[identifier]
        statuses = {status for status, _ in entries}
        if _FAILED in statuses:
            status = _FAILED
        elif _PASSED in statuses:
            status = _PASSED
        else:
            status = _SKIPPED
        durations = tuple(
            d for s, d in entries if s in (_PASSED, _FAILED) and d is not None
        )
        outcomes.append(TestOutcome(identifier, status, durations))
    return tuple(outcomes)


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Classify tests across ordered CI runs.

    ``runs`` must be ordered oldest to newest; the last executed outcome of a
    test is the "latest" one used for regression detection.

    Raises:
        TypeError: if ``runs`` is not a sequence of JUnit reports.
        ValueError: if any report contains a DOCTYPE or is malformed.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit reports")

    histories: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for report in runs:
        for outcome in parse_junit_outcomes(report):
            histories.setdefault(outcome.identifier, [])
            durations.setdefault(outcome.identifier, [])
            histories[outcome.identifier].append(outcome.status)
            durations[outcome.identifier].extend(outcome.durations_s)

    classified: list[TestFlakiness] = []
    unclassified: list[str] = []
    for identifier in sorted(histories):
        history = histories[identifier]
        executed = [s for s in history if s in (_PASSED, _FAILED)]
        if not executed:
            unclassified.append(identifier)
            continue
        passed = executed.count(_PASSED)
        failed = executed.count(_FAILED)
        transitions = sum(a != b for a, b in zip(executed, executed[1:]))
        if failed == 0:
            classification = STABLE_PASS
        elif passed == 0:
            classification = STABLE_FAIL
        elif executed[-1] == _FAILED and passed > 0 and transitions == 1:
            classification = NEWLY_REGRESSED
        else:
            classification = FLAKY
        flip_rate = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0
        classified.append(
            TestFlakiness(
                identifier=identifier,
                classification=classification,
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=history.count(_SKIPPED),
                pass_rate=passed / len(executed),
                flip_rate=flip_rate,
                p95_duration_s=_percentile(sorted(durations[identifier]), 0.95),
                rank=0,
            )
        )

    ranked = sorted(classified, key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    tests = tuple(
        replace(t, rank=position)
        for position, t in enumerate(ranked, start=1)
    )
    return FlakinessReport(
        run_count=len(runs),
        tests=tests,
        unclassified=tuple(unclassified),
    )


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [
            {
                "classification": t.classification,
                "executed": t.executed,
                "failed": t.failed,
                "flip_rate": t.flip_rate,
                "identifier": t.identifier,
                "p95_duration_s": t.p95_duration_s,
                "pass_rate": t.pass_rate,
                "passed": t.passed,
                "rank": t.rank,
                "skipped": t.skipped,
            }
            for t in report.tests
        ],
        "unclassified": list(report.unclassified),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flip rate, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Passed/Executed | Pass rate | Flip rate | Failed | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for t in report.tests:
        p95 = "-" if t.p95_duration_s is None else f"{t.p95_duration_s:.3f}"
        lines.append(
            f"| {t.rank} | {_escape_cell(t.identifier)} | {t.classification} "
            f"| {t.passed}/{t.executed} | {t.pass_rate * 100:.2f}% "
            f"| {t.flip_rate * 100:.2f}% | {t.failed} | {p95} |"
        )
    if report.unclassified:
        names = ", ".join(_escape_cell(name) for name in report.unclassified)
        lines += ["", f"Not executed in any run (skipped or absent): {names}"]
    return "\n".join(lines) + "\n"


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return _FAILED
    if child_tags & _SKIPPED_TAGS:
        return _SKIPPED
    return _PASSED


def _duration(testcase: ET.Element) -> float | None:
    raw = testcase.get("time")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _percentile(sorted_values: list[float], fraction: float) -> float | None:
    """Linear-interpolation percentile of an ascending list; None if empty."""
    if not sorted_values:
        return None
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")

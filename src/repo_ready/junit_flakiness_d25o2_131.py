"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order;
the outcome of every test case in every run is collected and classified as:

* ``stable_pass``      - the test ran at least once and always passed.
* ``stable_fail``      - the test ran at least once and always failed.
* ``flaky``            - the test both passed and failed across runs.
* ``newly_regressed``  - the test passed in every earlier run in which it ran,
  then failed in the most recent run in which it ran.

Skipped runs are excluded from pass-rate denominators.  A test that only ever
skipped is classified as ``stable_pass`` only if it was never failed; it is
reported with ``runs_passed == runs_failed == 0`` and the pass rate ``None``.

XML is parsed with :mod:`xml.etree.ElementTree`; documents containing a
``<!DOCTYPE>`` declaration are rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run, with its duration in seconds."""

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class RunReport:
    """Parsed cases of one CI run, in report order."""

    name: str
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history and classification of one test identifier.

    ``pass_rate`` is ``passed / (passed + failed)`` over runs where the test
    was not skipped, rounded to 4 decimals, or ``None`` if never executed.
    ``duration_p95`` is the nearest-rank 95th percentile of the durations of
    all non-skipped executions, or ``None`` if there were none.
    """

    identifier: str
    classification: str
    runs_total: int
    runs_passed: int
    runs_failed: int
    runs_skipped: int
    pass_rate: float | None
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    run_count: int
    tests: tuple[TestClassification, ...] = field(default_factory=tuple)

    def by_classification(self, classification: str) -> tuple[TestClassification, ...]:
        """Return the tests with the given classification, in report order."""
        return tuple(t for t in self.tests if t.classification == classification)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a JUnit ``time`` attribute; missing or blank means 0.0."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time attribute: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be a finite non-negative number: {raw!r}")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(element.get("time")),
    )


def parse_junit_run(name: str, xml_text: str) -> RunReport:
    """Parse one JUnit XML report into a :class:`RunReport`.

    Every ``<testcase>`` element is counted whatever its nesting; namespaces
    are ignored.  Empty or whitespace-only input yields a run with no cases.

    Raises:
        TypeError: if ``name`` or ``xml_text`` is not a string.
        ValueError: if ``name`` is blank, the document declares a DOCTYPE,
            is malformed, or has an invalid ``time`` attribute.  Messages
            never include document content.
    """
    if not isinstance(name, str):
        raise TypeError("run name must be a str")
    if not name.strip():
        raise ValueError("run name must not be blank")
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")

    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return RunReport(name=name, cases=())
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )
    return RunReport(name=name, cases=cases)


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: ``sorted[ceil(0.95 * n) - 1]``."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its non-skipped statuses in chronological order."""
    executed = [s for s in statuses if s != SKIPPED]
    if not executed:
        return STABLE_PASS
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    if executed[-1] == FAILED and all(s == PASSED for s in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Iterable[RunReport]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test identifier.

    ``runs`` must be in chronological order (oldest first).  Tests are
    returned sorted by identifier.

    Raises:
        TypeError: if an element of ``runs`` is not a :class:`RunReport`.
    """
    ordered_runs = list(runs)
    for run in ordered_runs:
        if not isinstance(run, RunReport):
            raise TypeError("runs must contain RunReport instances")

    history: dict[str, list[CaseResult]] = {}
    for run in ordered_runs:
        for case in run.cases:
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestClassification] = []
    for identifier in sorted(history):
        results = history[identifier]
        passed = sum(1 for r in results if r.status == PASSED)
        failed = sum(1 for r in results if r.status == FAILED)
        skipped = sum(1 for r in results if r.status == SKIPPED)
        executed = passed + failed
        pass_rate = round(passed / executed, 4) if executed else None
        durations = [r.duration for r in results if r.status != SKIPPED]
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify([r.status for r in results]),
                runs_total=len(results),
                runs_passed=passed,
                runs_failed=failed,
                runs_skipped=skipped,
                pass_rate=pass_rate,
                duration_p95=_nearest_rank_p95(durations),
            )
        )
    return FlakinessReport(run_count=len(ordered_runs), tests=tuple(tests))


def _rank_key(test: TestClassification) -> tuple[float, int, str]:
    """Sort key: most flaky first, then most failures, then identifier."""
    flakiness = 0.0 if test.pass_rate is None else 1.0 - test.pass_rate
    return (-flakiness, -test.runs_failed, test.identifier)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_total": t.runs_total,
                "runs_passed": t.runs_passed,
                "runs_failed": t.runs_failed,
                "runs_skipped": t.runs_skipped,
                "pass_rate": t.pass_rate,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked by flakiness, then failures."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failed | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    ranked = sorted(report.tests, key=_rank_key)
    for rank, t in enumerate(ranked, start=1):
        rate = "n/a" if t.pass_rate is None else f"{t.pass_rate:.4f}"
        p95 = "n/a" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {t.identifier} | {t.classification} | {rate} "
            f"| {t.runs_failed} | {t.runs_skipped} | {p95} |"
        )
    return "\n".join(lines) + "\n"

"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration -- anywhere, in any case
-- is rejected before parsing, so no entity is ever defined or expanded.

Runs are given oldest first.  For every test that executed (passed or failed)
in at least one run, the classifier reports:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  the test used to pass and fails from some run up to the latest one;
* ``flaky`` -- any other mix of passes and failures.

Skipped runs and runs where the test is absent are ignored by the
classification; tests that never executed are listed separately as skipped.
Pass rates are exact fractions and the duration p95 uses the nearest-rank
method over executed runs, so the output is fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Severity used when one run reports the same test identifier more than once.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class RunOutcome:
    """The outcome of one test in one CI run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    duration_p95: float
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passes, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus tests that never executed."""

    tests: tuple[TestFlakiness, ...]
    skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing, invalid or negative values are 0."""
    try:
        value = float((raw or "").strip())
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _testcase_outcome(testcase: ET.Element) -> tuple[str, RunOutcome]:
    """Return the identifier and outcome of one ``<testcase>`` element."""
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
    return identifier, RunOutcome(status, _duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, RunOutcome]:
    """Parse one JUnit XML report into ``{identifier: RunOutcome}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  When an
    identifier repeats within the report, the most severe status wins
    (failed over passed over skipped) and the durations are summed.
    Empty or whitespace-only input yields an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an unexpected root element.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    outcomes: dict[str, RunOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, outcome = _testcase_outcome(element)
        previous = outcomes.get(identifier)
        if previous is not None:
            status = max(previous.status, outcome.status, key=_SEVERITY.__getitem__)
            outcome = RunOutcome(status, previous.duration + outcome.duration)
        outcomes[identifier] = outcome
    return outcomes


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the executed (passed/failed) statuses of one test, in order."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _triage_key(test: TestFlakiness) -> tuple[int, int, str]:
    """Most flips first, then most failures, then identifier."""
    return (-test.flips, -test.failures, test.identifier)


def classify_runs(runs: Sequence[Mapping[str, RunOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a :class:`FlakinessReport`."""
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    skipped: list[str] = []
    for identifier in identifiers:
        history = [run.get(identifier) for run in runs]
        executed = [o for o in history if o is not None and o.status != SKIPPED]
        if not executed:
            skipped.append(identifier)
            continue
        statuses = [outcome.status for outcome in executed]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                passes=statuses.count(PASSED),
                failures=statuses.count(FAILED),
                skips=sum(1 for o in history if o is not None and o.status == SKIPPED),
                flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
                duration_p95=_p95([outcome.duration for outcome in executed]),
                history="".join(
                    _HISTORY_SYMBOLS[o.status if o is not None else None]
                    for o in history
                ),
            )
        )
    return FlakinessReport(tests=tuple(sorted(tests, key=_triage_key)), skipped=tuple(skipped))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "skipped": list(report.skipped),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "executed": test.executed,
                "failures": test.failures,
                "flips": test.flips,
                "history": test.history,
                "identifier": test.identifier,
                "pass_rate": f"{test.passes}/{test.executed}",
                "passes": test.passes,
                "skips": test.skips,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in triage order."""
    lines = ["## Flaky test triage", ""]
    if report.tests:
        lines += [
            "| Test | Classification | Flips | Failures | Pass rate | p95 (s) | History |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for test in report.tests:
            lines.append(
                f"| {_md_cell(test.identifier)} | {test.classification} | {test.flips}"
                f" | {test.failures} | {float(test.pass_rate) * 100:.2f}%"
                f" ({test.passes}/{test.executed}) | {test.duration_p95:.3f}"
                f" | `{test.history}` |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped:
        lines += ["", "Never executed: " + ", ".join(_md_cell(i) for i in report.skipped)]
    return "\n".join(lines) + "\n"

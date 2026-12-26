"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`analyze_runs` takes JUnit XML documents for an ordered series of CI
runs (oldest first) and classifies every test that executed at least once:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the test passed in one or more earlier runs, then failed in every run
    since (a single contiguous failing streak that ends with the latest run).
``flaky``
    the test changed outcome across runs in any other way (for example it
    failed and later recovered, or alternated).

Skipped runs are not executed and are excluded from pass rates and
classification.  Tests that were only ever skipped are listed as
``unclassified``.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entities are defined or expanded (fail-closed).  Free text such as failure
messages and captured output is never copied into the report.

:func:`to_json` and :func:`to_markdown` render a report with a fixed key
order and a fixed row order, so identical input always yields identical
output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_UNNAMED = "<unnamed>"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_REJECTED_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from one run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across all runs."""

    identifier: str
    category: str
    outcomes: str  # one letter per observed run: P(assed), F(ailed), S(kipped)
    passed: int
    failed: int
    skipped: int
    executed: int
    pass_rate: float
    flip_count: int
    flip_rate: float
    duration_p95: float | None

    @property
    def sort_key(self) -> tuple[Fraction, int, str]:
        """Ranking key: most flaky first, then most failures, then name."""
        return (-_flip_fraction(self), -self.failed, self.identifier)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`."""

    run_count: int
    tests: tuple[TestHistory, ...] = field(default_factory=tuple)
    unclassified: tuple[str, ...] = field(default_factory=tuple)

    def by_category(self, category: str) -> tuple[TestHistory, ...]:
        """Return the ranked tests in one category."""
        return tuple(test for test in self.tests if test.category == category)


def _flip_fraction(history: TestHistory) -> Fraction:
    if history.executed < 2:
        return Fraction(0)
    return Fraction(history.flip_count, history.executed - 1)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or _UNNAMED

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
        duration=_parse_duration(element.get("time"), identifier),
    )


def parse_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its test cases, in report order.

    Empty or whitespace-only input and documents without any ``<testcase>``
    yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element, or has an
            invalid ``time`` attribute.  Messages never include document text.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _REJECTED_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status(cases: Sequence[CaseResult]) -> str | None:
    """Collapse duplicate identifiers within one run: fail > pass > skip."""
    statuses = {case.status for case in cases}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    if SKIPPED in statuses:
        return SKIPPED
    return None


def _classify(executed: str) -> str:
    """Classify an executed-outcome string of ``P``/``F`` letters."""
    if all(letter == "P" for letter in executed):
        return STABLE_PASS
    if all(letter == "F" for letter in executed):
        return STABLE_FAIL
    # P+ F+ with the failing block reaching the latest run.
    stripped = executed.lstrip("P")
    if (
        executed.startswith("P")
        and stripped
        and set(stripped) == {"F"}
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: ``sorted[ceil(0.95 * n) - 1]``."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def analyze_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) and classify tests.

    Raises:
        TypeError: if ``xml_documents`` is a string or contains a non-string.
        ValueError: propagated from :func:`parse_run` for any bad document.
    """
    if isinstance(xml_documents, str):
        raise TypeError("xml_documents must be a sequence of XML strings")

    # identifier -> list of (run status, duration) for every run it appeared in
    observations: dict[str, list[tuple[str, float | None]]] = {}
    run_count = 0
    for document in xml_documents:
        cases = parse_run(document)
        run_count += 1
        by_identifier: dict[str, list[CaseResult]] = {}
        for case in cases:
            by_identifier.setdefault(case.identifier, []).append(case)
        for identifier, group in by_identifier.items():
            status = _run_status(group)
            durations = [case.duration for case in group if case.duration is not None]
            duration = max(durations) if durations else None
            observations.setdefault(identifier, []).append((status, duration))

    tests: list[TestHistory] = []
    unclassified: list[str] = []
    for identifier in sorted(observations):
        entries = observations[identifier]
        letters = "".join(
            {PASSED: "P", FAILED: "F", SKIPPED: "S"}[status] for status, _ in entries
        )
        executed = letters.replace("S", "")
        if not executed:
            unclassified.append(identifier)
            continue
        passed = executed.count("P")
        failed = executed.count("F")
        flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        durations = [
            duration
            for (status, duration) in entries
            if status != SKIPPED and duration is not None
        ]
        tests.append(
            TestHistory(
                identifier=identifier,
                category=_classify(executed),
                outcomes=letters,
                passed=passed,
                failed=failed,
                skipped=letters.count("S"),
                executed=len(executed),
                pass_rate=passed / len(executed),
                flip_count=flips,
                flip_rate=float(
                    Fraction(flips, len(executed) - 1) if len(executed) > 1 else 0
                ),
                duration_p95=_p95(durations),
            )
        )

    ranked = tuple(sorted(tests, key=lambda test: test.sort_key))
    return FlakinessReport(
        run_count=run_count,
        tests=ranked,
        unclassified=tuple(unclassified),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dictionary with a fixed, sorted structure."""
    return {
        "run_count": report.run_count,
        "categories": {
            category: len(report.by_category(category)) for category in CATEGORIES
        },
        "tests": [
            {
                "identifier": test.identifier,
                "category": test.category,
                "outcomes": test.outcomes,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "flip_count": test.flip_count,
                "flip_rate": test.flip_rate,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
        "unclassified": list(report.unclassified),
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
    ]
    lines.append("| Rank | Test | Category | Outcomes | Pass rate | Failures | Flip rate | p95 (s) |")
    lines.append("| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.category} | "
            f"{test.outcomes} | {test.passed}/{test.executed} "
            f"({test.pass_rate * 100:.2f}%) | {test.failed} | "
            f"{test.flip_rate:.4f} | {p95} |"
        )
    if report.unclassified:
        lines.extend(["", "## Unclassified (skipped in every run)", ""])
        lines.extend(f"- {_md_cell(identifier)}" for identifier in report.unclassified)
    return "\n".join(lines) + "\n"

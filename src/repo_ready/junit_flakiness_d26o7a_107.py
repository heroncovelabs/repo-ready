"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness report.

Each run is one JUnit XML document (``<testsuites>`` or ``<testsuite>`` root).
Every ``<testcase>`` yields one outcome: a ``<failure>`` or ``<error>`` child
means failed, a ``<skipped>`` child means skipped, anything else passed.  The
optional ``time`` attribute gives the duration in seconds.

Per test identifier, the executed outcomes (passed/failed, skipped excluded)
across the ordered runs are classified as:

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - passed in an initial stretch of runs, then failed
  in every later run (a single pass-to-fail transition that ends failing);
* ``flaky``            - any other mix of passes and failures.

Tests skipped in every run have no executed outcome and are listed under
``skipped_only`` rather than classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected fail-closed before
parsing.  Error messages never include document content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_PASS = "pass"
_FAIL = "fail"
_SKIP = "skip"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DANGEROUS_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome in one run."""

    identifier: str
    status: str  # _PASS, _FAIL or _SKIP
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across ordered runs."""

    identifier: str
    classification: str
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flakiness: float
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs_seen": self.runs_seen,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "flakiness": self.flakiness,
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered sequence of CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...] = field(default=())

    def ranked(self) -> tuple[TestFlakiness, ...]:
        """Tests ordered by flakiness, then failure count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.flakiness, -t.failed, t.identifier),
            )
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "run_count": self.run_count,
            "counts": {c: self._count(c) for c in CLASSIFICATIONS},
            "tests": [t.to_dict() for t in self.ranked()],
            "skipped_only": sorted(self.skipped_only),
        }

    def to_json(self) -> str:
        """Deterministic JSON (sorted keys, fixed indentation)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table, ranked like :meth:`ranked`."""
        lines = [
            f"# Flaky test triage ({self.run_count} runs)",
            "",
            "| Rank | Test | Classification | Flakiness | Failed | Executed "
            "| Pass rate | p95 duration (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, t in enumerate(self.ranked(), start=1):
            pass_rate = "n/a" if t.pass_rate is None else repr(t.pass_rate)
            p95 = "n/a" if t.duration_p95 is None else repr(t.duration_p95)
            lines.append(
                f"| {rank} | {_md_escape(t.identifier)} | {t.classification} "
                f"| {t.flakiness!r} | {t.failed} | {t.executed} "
                f"| {pass_rate} | {p95} |"
            )
        if self.skipped_only:
            lines += ["", "Skipped in every run: "
                      + ", ".join(_md_escape(s) for s in sorted(self.skipped_only))]
        return "\n".join(lines) + "\n"

    def _count(self, classification: str) -> int:
        return sum(1 for t in self.tests if t.classification == classification)


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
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
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = _FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIP
    else:
        status = _PASS
    duration = _parse_duration(element.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case outcomes in report order.

    Empty or whitespace-only input and documents without ``<testcase>``
    elements (empty suites) yield no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DANGEROUS_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed pass/fail outcomes."""
    if all(o == _PASS for o in outcomes):
        return STABLE_PASS
    if all(o == _FAIL for o in outcomes):
        return STABLE_FAIL
    first_fail = outcomes.index(_FAIL)
    if (
        outcomes[-1] == _FAIL
        and all(o == _PASS for o in outcomes[:first_fail])
        and all(o == _FAIL for o in outcomes[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(run_xmls: Iterable[str]) -> FlakinessReport:
    """Aggregate ordered CI runs (each a JUnit XML string, oldest first).

    Within one run, a test with several cases is failed if any case failed,
    otherwise passed if any case passed, otherwise skipped.

    Raises:
        ValueError / TypeError: as :func:`parse_junit_xml`.
    """
    # identifier -> per-run list of (status, duration), in run order
    history: dict[str, list[tuple[str, float | None]]] = {}
    run_count = 0
    for xml_text in run_xmls:
        run_count += 1
        cases = parse_junit_xml(xml_text)
        merged: dict[str, tuple[str, float | None]] = {}
        for case in cases:
            prev = merged.get(case.identifier)
            status = case.status
            duration = case.duration
            if prev is not None:
                status = _merge_status(prev[0], status)
                duration = duration if duration is not None else prev[1]
            merged[case.identifier] = (status, duration)
        for identifier, (status, duration) in merged.items():
            history.setdefault(identifier, []).append((status, duration))
        # Tests absent from this run keep their earlier history unchanged.

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        entries = history[identifier]
        executed = [(s, d) for s, d in entries if s != _SKIP]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [s for s, _ in executed]
        passed = outcomes.count(_PASS)
        failed = outcomes.count(_FAIL)
        n = len(outcomes)
        transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        durations = [d for _, d in executed if d is not None]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                runs_seen=len(entries),
                executed=n,
                passed=passed,
                failed=failed,
                skipped=len(entries) - n,
                pass_rate=passed / n,
                flakiness=transitions / (n - 1) if n > 1 else 0.0,
                duration_p95=_p95(durations),
            )
        )
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _merge_status(a: str, b: str) -> str:
    if _FAIL in (a, b):
        return _FAIL
    if _PASS in (a, b):
        return _PASS
    return _SKIP

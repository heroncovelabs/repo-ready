"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_xml` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with :mod:`xml.etree.ElementTree` and returns its test case
outcomes with durations.  Documents containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration are rejected before parsing (fail-closed), so no DTD or entity is
ever processed.

:func:`aggregate_runs` takes the parsed reports of ordered CI runs and
classifies every test that executed at least once:

``stable_pass``
    executed and passed in every run where it executed.
``stable_fail``
    executed and failed in every run where it executed.
``newly_regressed``
    passed in one or more earlier runs, then failed in every run since, with
    no recovery.
``flaky``
    any other mix of passes and failures (status flips between runs).

Skipped results are excluded from pass rates and classification.  Tests that
were only ever skipped are reported under ``unclassified``.

Pass rates and flakiness are exact :class:`fractions.Fraction` values; the p95
duration uses the nearest-rank method over the durations of executed runs.
:func:`render_json` and :func:`render_markdown` are deterministic: same input,
same bytes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


class JUnitParseError(ValueError):
    """The JUnit document is malformed or not a supported shape."""


class UnsafeXMLError(JUnitParseError):
    """The document declares a DTD or entities and was rejected unparsed."""


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one report.

    ``identifier`` is ``classname.name`` (or ``name`` without a classname).
    ``status`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    ``duration`` is the ``time`` attribute in seconds (0.0 when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestEntry:
    """Aggregated history of one test across ordered runs."""

    identifier: str
    category: str | None  # None when the test was only ever skipped
    runs_seen: int  # runs in which the test appeared at all
    executed: int  # runs with a passed or failed result
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flakiness: Fraction | None  # status flips / (executed - 1)
    duration_p95: float | None
    rank: int | None = None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of all tests seen across the runs."""

    runs: int
    entries: tuple[TestEntry, ...]  # ranked, classified tests only
    unclassified: tuple[TestEntry, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of classified tests per category, all categories present."""
        counts = {category: 0 for category in CATEGORIES}
        for entry in self.entries:
            counts[entry.category] += 1
        return counts


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _check_no_declarations(data: str | bytes) -> None:
    """Reject DOCTYPE/ENTITY markup, including UTF-16 encoded input."""
    candidates: list[str] = []
    if isinstance(data, bytes):
        candidates.append(data.decode("latin-1"))
        if data.startswith(_UTF16_BOMS):
            try:
                candidates.append(data.decode("utf-16"))
            except UnicodeDecodeError as exc:
                raise JUnitParseError("undecodable UTF-16 JUnit document") from exc
    else:
        candidates.append(data)
    for text in candidates:
        if _FORBIDDEN_DECL_RE.search(text):
            raise UnsafeXMLError(
                "JUnit document declares a DOCTYPE or ENTITY; rejected"
            )


def _parse_duration(raw: str | None, identifier: str) -> float:
    if raw is None or raw.strip() == "":
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError(
            f"invalid time attribute for test {identifier!r}"
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time attribute for test {identifier!r}")
    return value


def parse_junit_xml(data: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case outcomes, in order.

    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY payloads and
    :class:`JUnitParseError` for malformed XML or unsupported root elements.
    An empty ``<testsuite/>`` yields an empty tuple.
    """
    _check_no_declarations(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc

    if root.tag == "testsuites":
        suites = root.findall("testsuite")
    elif root.tag == "testsuite":
        suites = [root]
    else:
        raise JUnitParseError(f"unsupported root element <{root.tag}>")

    results: list[CaseResult] = []
    for suite in suites:
        for case in suite.findall("testcase"):
            classname = case.get("classname", "")
            name = case.get("name", "")
            identifier = f"{classname}.{name}" if classname else name
            if not identifier:
                raise JUnitParseError("testcase without a name")
            tags = {child.tag for child in case}
            if tags & {"failure", "error"}:
                status = FAILED
            elif "skipped" in tags:
                status = SKIPPED
            else:
                status = PASSED
            duration = _parse_duration(case.get("time"), identifier)
            results.append(CaseResult(identifier, status, duration))
    return tuple(results)


# ---------------------------------------------------------------------------
# Aggregation and classification
# ---------------------------------------------------------------------------


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # integer ceil(0.95 * n)
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> tuple[str, int]:
    """Return ``(category, flips)`` for an ordered list of executed statuses.

    ``statuses`` contains only PASSED/FAILED and is non-empty.
    """
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if flips == 0:
        return (STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL), flips
    # newly_regressed: passes, then failures to the end, with no recovery.
    if statuses[-1] == FAILED and flips == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED, flips
    return FLAKY, flips


def aggregate_runs(runs: Iterable[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every test across the ordered ``runs`` (oldest first)."""
    history: dict[str, list[CaseResult]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for result in run:
            history.setdefault(result.identifier, []).append(result)

    classified: list[TestEntry] = []
    unclassified: list[TestEntry] = []
    for identifier in sorted(history):
        results = history[identifier]
        executed = [r for r in results if r.status != SKIPPED]
        passed = sum(1 for r in executed if r.status == PASSED)
        failed = len(executed) - passed
        skipped = len(results) - len(executed)
        if not executed:
            unclassified.append(TestEntry(
                identifier, None, len(results), 0, 0, 0, skipped,
                None, None, None,
            ))
            continue
        category, flips = _classify([r.status for r in executed])
        flakiness = (
            Fraction(flips, len(executed) - 1) if len(executed) > 1
            else Fraction(0)
        )
        classified.append(TestEntry(
            identifier=identifier,
            category=category,
            runs_seen=len(results),
            executed=len(executed),
            passed=passed,
            failed=failed,
            skipped=skipped,
            pass_rate=Fraction(passed, len(executed)),
            flakiness=flakiness,
            duration_p95=_p95([r.duration for r in executed]),
        ))

    # Rank: most flaky first, then most failures, then identifier.
    classified.sort(key=lambda e: (-e.flakiness, -e.failed, e.identifier))
    ranked = tuple(
        dataclasses.replace(e, rank=index)
        for index, e in enumerate(classified, start=1)
    )
    return FlakinessReport(run_count, ranked, tuple(unclassified))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _entry_dict(entry: TestEntry) -> dict[str, object]:
    return {
        "identifier": entry.identifier,
        "category": entry.category,
        "rank": entry.rank,
        "runs_seen": entry.runs_seen,
        "executed": entry.executed,
        "passed": entry.passed,
        "failed": entry.failed,
        "skipped": entry.skipped,
        "pass_rate": None if entry.pass_rate is None else str(entry.pass_rate),
        "flakiness": None if entry.flakiness is None else str(entry.flakiness),
        "duration_p95": entry.duration_p95,
    }


def render_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fractions as ``"p/q"`` strings."""
    payload = {
        "runs": report.runs,
        "counts": report.counts(),
        "tests": [_entry_dict(e) for e in report.entries],
        "unclassified": [_entry_dict(e) for e in report.unclassified],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Markdown triage table, ranked by flakiness then failure count."""
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Category | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 duration (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in report.entries:
        lines.append(
            f"| {e.rank} | {_md_cell(e.identifier)} | {e.category} "
            f"| {e.executed} | {e.passed} | {e.failed} | {e.skipped} "
            f"| {float(e.pass_rate) * 100:.2f}% "
            f"| {float(e.flakiness) * 100:.2f}% "
            f"| {e.duration_p95:.3f} |"
        )
    if report.unclassified:
        lines += ["", "## Unclassified (only skipped)", ""]
        lines += [f"- {_md_cell(e.identifier)}" for e in report.unclassified]
    return "\n".join(lines) + "\n"

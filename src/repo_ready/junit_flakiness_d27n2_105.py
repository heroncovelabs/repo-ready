"""Parse JUnit XML from ordered CI runs and classify flaky tests.

``parse_junit_run`` turns one JUnit XML report into a tuple of
:class:`TestOutcome` values.  Parsing uses :mod:`xml.etree.ElementTree` with a
``TreeBuilder`` subclass whose ``doctype()`` hook raises, installed as the
target of the ``XMLParser``.  The parser itself therefore refuses any DOCTYPE
(the only place entities can be declared) whatever the byte encoding, including
UTF-16 without a byte order mark, which expat detects on its own.  The refusal
is fail-closed: the document is rejected before any entity can be defined.

``classify_runs`` aggregates outcomes across ordered runs (oldest first) and
assigns each executed test one classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: earlier executed runs all passed and the latest failed;
- ``flaky``: any other mix of passes and failures.

Skipped runs are not executed and do not count toward pass rates.  Tests that
were only ever skipped are listed separately in ``skipped_only``.

Pass rates and flakiness scores are exact :class:`fractions.Fraction` values.
``duration_p95`` uses the nearest-rank method over the durations of executed
runs.  JSON and Markdown renderings are sorted so identical inputs always
produce identical output.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_STATUSES = (PASSED, FAILED, SKIPPED)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class _DoctypeRefused(Exception):
    """Raised by the parser target when a DOCTYPE is seen."""


class _RefusingTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser hook
        raise _DoctypeRefused()


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float = 0.0

    def __post_init__(self) -> None:
        if not self.identifier:
            raise ValueError("test identifier must be non-empty")
        if self.status not in _STATUSES:
            raise ValueError(f"unknown test status: {self.status!r}")
        if (
            isinstance(self.duration, bool)
            or not isinstance(self.duration, (int, float))
            or not math.isfinite(self.duration)
            or self.duration < 0
        ):
            raise ValueError("test duration must be a finite non-negative number")


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history of one test across ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_observed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float


@dataclass(frozen=True)
class TriageReport:
    """Classification of every executed test plus skipped-only identifiers."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_outcome(testcase: ET.Element) -> TestOutcome:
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
    return TestOutcome(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def _merge_repeats(outcomes: Iterable[TestOutcome]) -> tuple[TestOutcome, ...]:
    """Collapse repeated identifiers within one run into a single outcome.

    A test that failed in any repeat is failed, otherwise passed if any repeat
    passed, otherwise skipped.  Durations are summed.
    """
    order: list[str] = []
    merged: dict[str, list] = {}
    for outcome in outcomes:
        if outcome.identifier not in merged:
            order.append(outcome.identifier)
            merged[outcome.identifier] = [set(), 0.0]
        merged[outcome.identifier][0].add(outcome.status)
        merged[outcome.identifier][1] += outcome.duration
    result = []
    for identifier in order:
        statuses, duration = merged[identifier]
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        result.append(TestOutcome(identifier, status, duration))
    return tuple(result)


def parse_junit_run(data: str | bytes) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into outcomes in report order.

    ``data`` may be bytes (any encoding the XML parser understands) or text.
    Every ``<testcase>`` element is counted regardless of nesting; namespaces
    are ignored.  Empty or whitespace-only input yields no outcomes.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.  Messages never include document content.
    """
    if isinstance(data, str):
        text = data.lstrip(_BOM)
        if not text.strip():
            return ()
        payload = text.encode("utf-8")
    elif isinstance(data, (bytes, bytearray)):
        payload = bytes(data)
        if not payload.strip():
            return ()
    else:
        raise TypeError("junit data must be str or bytes")

    parser = ET.XMLParser(target=_RefusingTreeBuilder())
    try:
        parser.feed(payload)
        root = parser.close()
    except _DoctypeRefused:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration is refused"
        ) from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return _merge_repeats(
        _case_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: the smallest value covering 95% of samples."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) using integers
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed statuses (oldest first)."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    earlier, latest = statuses[:-1], statuses[-1]
    if latest == FAILED and earlier and all(s == PASSED for s in earlier):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Iterable[TestOutcome]]) -> TriageReport:
    """Aggregate outcomes across ordered runs (oldest first).

    Each element of ``runs`` is the outcomes of one CI run, typically the
    result of :func:`parse_junit_run`.  A test appearing in only some runs is
    judged on the runs where it appears.
    """
    history: dict[str, list[TestOutcome]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for outcome in run:
            history.setdefault(outcome.identifier, []).append(outcome)

    tests: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        observations = history[identifier]
        executed = [o for o in observations if o.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [o.status for o in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        skipped = len(observations) - len(executed)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = (
            Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        )
        tests.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(statuses),
                runs_observed=len(observations),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=Fraction(passed, len(executed)),
                flakiness=flakiness,
                duration_p95=_p95([o.duration for o in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return TriageReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def to_json(report: TriageReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": t.classification,
                "duration_p95": t.duration_p95,
                "failed": t.failed,
                "flakiness": _fraction_text(t.flakiness),
                "identifier": t.identifier,
                "pass_rate": _fraction_text(t.pass_rate),
                "pass_rate_decimal": round(float(t.pass_rate), 4),
                "passed": t.passed,
                "runs_observed": t.runs_observed,
                "skipped": t.skipped,
            }
            for t in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: TriageReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failed | Runs | p95 (s) |",
        "| ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} | "
            f"{_fraction_text(t.pass_rate)} | {_fraction_text(t.flakiness)} | "
            f"{t.failed} | {t.runs_observed} | {t.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(
            _md_cell(name) for name in report.skipped_only
        )]
    return "\n".join(lines) + "\n"

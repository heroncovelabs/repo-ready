"""Classify flaky tests from the JUnit XML reports of several ordered CI runs.

Reports are given oldest first.  Tests are matched across runs by identifier
and every executed test gets exactly one classification:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: passed at first, then failed in every execution since;
- ``flaky``: any other mix, including fail-then-pass and tests that both
  passed and failed within a single run.

Skipped results and runs a test is absent from are not executions: they affect
neither the classification, the pass rate nor the durations.  Tests that never
executed carry no evidence, so they are listed separately and not classified.

Documents with a ``<!DOCTYPE>`` or ``<!ENTITY>`` declaration are rejected
before parsing, so no entity is ever defined or expanded.  Failure messages
and captured output are dropped, and errors never include document content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MIXED = "mixed"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_DURATION_RE = re.compile(
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?"
    r"|\.[0-9]+(?:[eE][+-]?[0-9]+)?"
)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``: its identifier, status and duration in seconds.

    ``status`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    ``duration_s`` is ``None`` when the report has no usable ``time``.
    """

    identifier: str
    status: str
    duration_s: float | None = None


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated outcomes of one executed test.

    ``flakiness`` is the share of consecutive executions whose outcome
    flipped; it is zero for every classification other than ``flaky``.
    ``history`` has one entry per run, oldest first.
    """

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float | None
    history: tuple[str, ...]

    @property
    def executions(self) -> int:
        """Number of results that passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked records plus the sorted identifiers of never-executed tests."""

    run_count: int
    tests: tuple[FlakinessRecord, ...]
    not_executed: tuple[str, ...]


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    The identifier is ``classname::name``; without a class name, the name of
    the closest named suite is used instead.  A ``<failure>`` or ``<error>``
    child takes precedence over ``<skipped>``.  XML namespaces are ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, is not a JUnit report, or has an unnamed test case.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _has_dtd(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except UnicodeEncodeError:
        raise ValueError("JUnit XML contains invalid characters") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: list[CaseResult] = []
    stack: list[tuple[ET.Element, str]] = [(root, "")]
    while stack:
        element, suite = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            results.append(_case_result(element, suite))
            continue
        if tag == "testsuite":
            suite = (element.get("name") or "").strip() or suite
        stack.extend((child, suite) for child in reversed(element))
    return tuple(results)


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report.

    Repeated results for a test within one run count as separate executions,
    in report order.  Tests are ranked by flakiness, then failure count (both
    descending), then classification and identifier.
    """
    by_run: list[dict[str, list[CaseResult]]] = []
    for run in runs:
        grouped: dict[str, list[CaseResult]] = {}
        for case in run:
            grouped.setdefault(case.identifier, []).append(case)
        by_run.append(grouped)

    records: list[FlakinessRecord] = []
    not_executed: list[str] = []
    for identifier in sorted(set().union(*by_run)):
        record = _aggregate(
            identifier, [grouped.get(identifier, []) for grouped in by_run]
        )
        if record is None:
            not_executed.append(identifier)
        else:
            records.append(record)

    records.sort(
        key=lambda record: (
            -record.flakiness,
            -record.failures,
            CLASSIFICATIONS.index(record.classification),
            record.identifier,
        )
    )
    return FlakinessReport(len(by_run), tuple(records), tuple(not_executed))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse and classify JUnit XML reports ordered from oldest to newest.

    A single invalid report fails the whole analysis with a ``ValueError``
    naming the 1-based position of the run.
    """
    if isinstance(xml_runs, (str, bytes)) or not isinstance(xml_runs, Sequence):
        raise TypeError("xml_runs must be a sequence of XML strings")
    runs = []
    for number, xml_text in enumerate(xml_runs, start=1):
        try:
            runs.append(parse_junit_run(xml_text))
        except ValueError as exc:
            raise ValueError(f"run {number}: {exc}") from None
    return classify_runs(runs)


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and tests in rank order.

    ``pass_rate`` and ``flakiness`` are unrounded floats; the matching
    ``*_exact`` keys hold the same value as a reduced fraction.
    """
    payload = {
        "run_count": report.run_count,
        "summary": _summary(report),
        "tests": [
            {
                "identifier": record.identifier,
                "classification": record.classification,
                "executions": record.executions,
                "passes": record.passes,
                "failures": record.failures,
                "skips": record.skips,
                "pass_rate": float(record.pass_rate),
                "pass_rate_exact": str(record.pass_rate),
                "flakiness": float(record.flakiness),
                "flakiness_exact": str(record.flakiness),
                "duration_p95_s": record.duration_p95_s,
                "history": list(record.history),
            }
            for record in report.tests
        ],
        "not_executed": list(report.not_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    summary = _summary(report)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        ", ".join(f"{name}: {summary[name]}" for name in CLASSIFICATIONS),
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Flakiness | Failures | Skips "
            "| Pass rate | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, record in enumerate(report.tests, start=1):
            p95 = record.duration_p95_s
            cells = (
                str(rank),
                _code_span(record.identifier),
                record.classification,
                f"{float(record.flakiness):.2%}",
                str(record.failures),
                str(record.skips),
                f"{record.passes}/{record.executions} ({float(record.pass_rate):.2%})",
                "n/a" if p95 is None else f"{p95:.3f}",
            )
            lines.append(f"| {' | '.join(cells)} |")
    else:
        lines.append("No executed tests.")
    if report.not_executed:
        lines += ["", "## Not executed", ""]
        lines += [f"- {_code_span(name)}" for name in report.not_executed]
    return "\n".join(lines) + "\n"


def _has_dtd(text: str) -> bool:
    """Whether a DTD declaration follows the prolog.

    A DOCTYPE is only legal after whitespace, comments and processing
    instructions; anywhere else it is either plain text (such as CDATA) or a
    syntax error that the XML parser rejects.
    """
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if text.startswith("<?", position):
            opener, closer = "<?", "?>"
        elif text.startswith("<!--", position):
            opener, closer = "<!--", "-->"
        else:
            declaration = text[position : position + len("<!DOCTYPE")].upper()
            return declaration.startswith(("<!DOCTYPE", "<!ENTITY"))
        end = text.find(closer, position + len(opener))
        if end < 0:
            return False  # unterminated, so not well-formed
        position = end + len(closer)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _case_result(testcase: ET.Element, suite: str) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("JUnit XML has a <testcase> without a name")
    owner = (testcase.get("classname") or "").strip() or suite

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=f"{owner}::{name}" if owner else name,
        status=status,
        duration_s=_parse_duration(testcase.get("time")),
    )


def _parse_duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute; unusable values yield ``None``."""
    text = (value or "").strip()
    if not _DURATION_RE.fullmatch(text):
        return None
    duration = float(text.replace(",", ""))
    return duration if math.isfinite(duration) else None


def _aggregate(
    identifier: str, runs: Sequence[Sequence[CaseResult]]
) -> FlakinessRecord | None:
    """Aggregate one test's results per run; ``None`` if it never executed."""
    history = tuple(_run_outcome(cases) for cases in runs)
    cases = [case for run in runs for case in run]
    executed = [case for case in cases if case.status != SKIPPED]
    if not executed:
        return None

    statuses = [case.status for case in executed]
    passes = statuses.count(PASSED)
    failures = len(statuses) - passes
    flips = sum(before != after for before, after in zip(statuses, statuses[1:]))
    if not failures:
        classification = STABLE_PASS
    elif not passes:
        classification = STABLE_FAIL
    elif flips == 1 and statuses[-1] == FAILED and MIXED not in history:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return FlakinessRecord(
        identifier=identifier,
        classification=classification,
        passes=passes,
        failures=failures,
        skips=len(cases) - len(executed),
        pass_rate=Fraction(passes, len(executed)),
        flakiness=(
            Fraction(flips, len(executed) - 1)
            if classification == FLAKY
            else Fraction(0)
        ),
        duration_p95_s=_p95(
            [case.duration_s for case in executed if case.duration_s is not None]
        ),
        history=history,
    )


def _run_outcome(cases: Sequence[CaseResult]) -> str:
    """Collapse one test's results within a single run."""
    if not cases:
        return ABSENT
    executed = {case.status for case in cases} - {SKIPPED}
    if not executed:
        return SKIPPED
    return MIXED if len(executed) > 1 else executed.pop()


def _p95(durations: Sequence[float]) -> float | None:
    """95th percentile, linearly interpolated between closest ranks."""
    if not durations:
        return None
    ordered = sorted(durations)
    lower, remainder = divmod(95 * (len(ordered) - 1), 100)
    if not remainder:
        return ordered[lower]
    return ordered[lower] + (ordered[lower + 1] - ordered[lower]) * (remainder / 100)


def _summary(report: FlakinessReport) -> dict[str, int]:
    """Count the tests in each classification."""
    found = [record.classification for record in report.tests]
    return {name: found.count(name) for name in CLASSIFICATIONS}


def _code_span(text: str) -> str:
    """Quote text as an inline code span that is safe in a table cell."""
    text = " ".join(text.split()).replace("|", "\\|")
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if longest else ""
    return f"{fence}{padding}{text}{padding}{fence}"

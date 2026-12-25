"""Classify flaky tests from the JUnit XML reports of several CI runs.

:func:`analyze_runs` takes one XML document per run, **oldest first**, and
:func:`render_json` / :func:`render_markdown` turn the result into a triage
table.  Every ``<testcase>`` is identified as ``classname.name`` and each of
its non-skipped executions is a pass or a fail.  Surefire ``<flakyFailure>`` /
``<flakyError>`` and ``<rerunFailure>`` / ``<rerunError>`` children count as
extra failed executions, and repeated ``<testcase>`` entries for one
identifier within a run are treated as retries of the same test.

Executions are read in run order, then document order.  A test is:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passing runs followed only by failing runs,
  with no run containing both outcomes;
- ``flaky``: any other mix of passes and failures.  Without commit data this
  includes a test that failed and was then fixed.

Skipped and absent runs do not affect classification.  Tests that never
executed are listed separately as ``skipped_only``.

The pass rate is the exact fraction of executions that passed.  Flakiness is
the fraction of consecutive executions whose outcome changed, and is zero for
tests that are not ``flaky``.  The duration p95 is the nearest-rank 95th
percentile of the ``time`` attributes of executed test cases.

Documents with a DTD are rejected, so no entity is ever defined or expanded.
Failure messages and captured output are never read into the results.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

# Tie-break order for tests with equal flakiness and failure count.
_PRIORITY = {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 2, STABLE_PASS: 3}

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError", "rerunFailure", "rerunError"})
_MARKDOWN_RE = re.compile(r"[\\`*_\[\]|~#]")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``attempts`` holds :data:`PASSED` / :data:`FAILED` in execution order and
    is empty for a skipped case.  ``duration`` is in seconds, or ``None``
    when missing, invalid or skipped.
    """

    identifier: str
    attempts: tuple[str, ...]
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across all runs.

    ``history`` has one entry per run: :data:`PASSED`, :data:`FAILED`,
    :data:`FLAKY` (both within that run), :data:`SKIPPED` or :data:`ABSENT`.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked test histories for a sequence of runs."""

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _has_dtd(text: str) -> bool:
    """Whether the prolog holds a ``<!`` construct other than a comment.

    A linear scan: whitespace, processing instructions and comments are
    skipped until the root element or a declaration is reached.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<?", position):
            opener, closer = "<?", "?>"
        elif text.startswith("<!--", position):
            opener, closer = "<!--", "-->"
        else:
            return text.startswith("<!", position)
        end = text.find(closer, position + len(opener))
        if end < 0:
            return False  # unterminated: the XML parser rejects it
        position = end + len(closer)


def _duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute, ignoring unusable values."""
    try:
        seconds = float(value) if value is not None else math.nan
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _case_result(testcase: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    tags = [_local_name(child.tag) for child in testcase]
    retries = (FAILED,) * sum(tag in _RETRY_TAGS for tag in tags)
    if _FAILURE_TAGS.intersection(tags):
        attempts = (FAILED, *retries)
    elif SKIPPED in tags:
        return CaseResult(identifier, retries, None)
    else:
        attempts = (*retries, PASSED)
    return CaseResult(identifier, attempts, _duration(testcase.get("time")))


def parse_junit_xml(xml_text: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    ``bytes`` must be UTF-8.  Empty or whitespace-only input has no cases.

    Raises:
        TypeError: if ``xml_text`` is neither ``str`` nor ``bytes``.
        ValueError: if the input is not UTF-8, declares a DOCTYPE or ENTITY,
            is not well-formed, or is not rooted at ``<testsuites>`` or
            ``<testsuite>``.  The message never includes document content.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML bytes must be UTF-8") from None
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be str or bytes")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _has_dtd(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    except ValueError:  # e.g. unencodable surrogate characters
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("not a JUnit XML report: unexpected root element")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcome(attempts: list[str]) -> str:
    """Collapse the executions of one test in one run."""
    seen = set(attempts)
    if not seen:
        return SKIPPED
    return FLAKY if len(seen) > 1 else attempts[0]


def _classify(history: tuple[str, ...]) -> str:
    """Classify the per-run outcomes of a test that executed at least once."""
    executed = [outcome for outcome in history if outcome not in (SKIPPED, ABSENT)]
    seen = set(executed)
    if seen == {PASSED}:
        return STABLE_PASS
    if seen == {FAILED}:
        return STABLE_FAIL
    if FLAKY not in seen:
        first_failure = executed.index(FAILED)
        if PASSED not in executed[first_failure:]:
            return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, computed with an integer rank."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def analyze_runs(runs: Iterable[str | bytes]) -> FlakinessReport:
    """Aggregate the JUnit XML reports of ordered CI runs, oldest first.

    Tests are ranked by flakiness, then failure count (both descending), then
    classification and identifier.

    Raises:
        TypeError: if ``runs`` is a single document rather than a sequence of
            documents, or holds something other than ``str`` or ``bytes``.
        ValueError: if any report is rejected by :func:`parse_junit_xml`; the
            message names the zero-based run index.
    """
    if isinstance(runs, (str, bytes)):
        raise TypeError("runs must be a sequence of XML documents")

    parsed: list[dict[str, list[str]]] = []
    durations: dict[str, list[float]] = {}
    for index, document in enumerate(runs):
        try:
            cases = parse_junit_xml(document)
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        run: dict[str, list[str]] = {}
        for case in cases:
            run.setdefault(case.identifier, []).extend(case.attempts)
            if case.duration is not None:
                durations.setdefault(case.identifier, []).append(case.duration)
        parsed.append(run)

    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(set().union(*parsed)):
        attempts = [a for run in parsed for a in run.get(identifier, ())]
        if not attempts:
            skipped_only.append(identifier)
            continue
        history = tuple(
            _run_outcome(run[identifier]) if identifier in run else ABSENT
            for run in parsed
        )
        classification = _classify(history)
        flakiness = Fraction(0)
        if classification == FLAKY:
            flips = sum(a != b for a, b in zip(attempts, attempts[1:]))
            flakiness = Fraction(flips, len(attempts) - 1)
        passes = attempts.count(PASSED)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=classification,
                history=history,
                passes=passes,
                failures=len(attempts) - passes,
                pass_rate=Fraction(passes, len(attempts)),
                flakiness=flakiness,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    tests.sort(
        key=lambda t: (
            -t.flakiness,
            -t.failures,
            _PRIORITY[t.classification],
            t.identifier,
        )
    )
    return FlakinessReport(len(parsed), tuple(tests), tuple(skipped_only))


def _ratio(value: Fraction) -> str:
    """Render an exact fraction, always with a denominator."""
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render a report as deterministic JSON; ``tests`` keep their ranking."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test": test.identifier,
                "classification": test.classification,
                "history": list(test.history),
                "passes": test.passes,
                "failures": test.failures,
                "pass_rate": _ratio(test.pass_rate),
                "flakiness": _ratio(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text inert inside a Markdown table cell."""
    text = " ".join(text.split())
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _MARKDOWN_RE.sub(lambda match: "\\" + match.group(0), text)
    return text.replace("@", "&#64;")


def render_markdown(report: FlakinessReport) -> str:
    """Render a report as a deterministic Markdown triage table."""
    lines = ["# Flaky test triage", "", f"Runs analysed: {report.run_count}", ""]
    if report.tests:
        lines.append(
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate"
            " | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            p95 = "-" if test.duration_p95 is None else str(test.duration_p95)
            lines.append(
                f"| {rank} | {_cell(test.identifier)} | {test.classification}"
                f" | {_ratio(test.flakiness)} | {test.failures}"
                f" | {_ratio(test.pass_rate)} | {p95} |"
            )
    else:
        lines.append("No executed tests.")
    if report.skipped_only:
        lines.extend(["", "## Skipped in every run", ""])
        lines.extend(f"- {_cell(identifier)}" for identifier in report.skipped_only)
    return "\n".join(lines) + "\n"

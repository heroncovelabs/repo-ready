"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

A *run* is one JUnit XML document (``str`` or ``bytes``); runs are given as a
list or tuple ordered from oldest to newest.  The root must be
``<testsuites>`` or ``<testsuite>``, suites may nest, and XML namespaces are
ignored.  Any ``<!DOCTYPE>`` declaration (the only place ``<!ENTITY>`` can
appear) is rejected before the element tree is built.

A test is identified by ``(classname, name)``.  Within a run a case with a
``<failure>`` or ``<error>`` child failed; otherwise one with ``<skipped>`` or
``status="notrun"`` was skipped; otherwise it passed.  Repeated entries for one
test in a run are merged: failed beats passed beats skipped, the longest
duration is kept, and a mix of passes and failures (or a Surefire
``<flakyFailure>``/``<flakyError>`` child) marks the run as retried-flaky.

Classification uses only the runs in which a test passed or failed (skipped
and absent runs are ignored):

- ``flaky``: any retried-flaky run, or any mix of passes and failures that is
  not ``newly_regressed``;
- ``newly_regressed``: one or more passes followed only by failures;
- ``stable_fail``: every result failed;
- ``stable_pass``: every result passed.

A single recovery (fail then pass) therefore counts as ``flaky``.  Tests never
passed or failed have no category and are listed separately as skipped-only.

``flakiness`` is ``(pass/fail transitions + retried-flaky runs) / observed
runs`` for flaky tests and zero otherwise, so it can exceed one.  The p95
duration uses the nearest-rank method over timed passed or failed runs.

Deliberate limits: ``time`` must be a plain or exponent-form non-negative
finite number of seconds (no thousands separators or decimal commas), and no
document size limit is imposed.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TIME_RE = re.compile(r"\+?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|#~])")


class JUnitError(ValueError):
    """A JUnit XML document is empty, malformed, unsafe or out of range."""


@dataclass(frozen=True)
class CaseResult:
    """The merged result of one test within one run."""

    classname: str
    name: str
    status: str
    duration: float | None
    retried_flaky: bool


@dataclass(frozen=True)
class TestTriage:
    """Aggregate history of one test that passed or failed at least once."""

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    category: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class TriageReport:
    """Ranked triage rows plus the sorted ``(classname, name)`` skipped-only."""

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...]


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _reject_doctype(*_args: object) -> None:
    raise JUnitError("JUnit XML with a DOCTYPE declaration is not supported")


def _load_root(document: str | bytes) -> ET.Element:
    """Safely parse a document, raising :class:`JUnitError` without content."""
    if isinstance(document, str):
        document = document.lstrip(_BOM)
    if not document.strip():
        raise JUnitError("JUnit XML document is empty")
    try:
        scanner = expat.ParserCreate()
        scanner.StartDoctypeDeclHandler = _reject_doctype
        scanner.Parse(document, True)
        return ET.fromstring(document)
    except JUnitError:
        raise
    except (expat.ExpatError, ET.ParseError, LookupError, ValueError):
        raise JUnitError("malformed or undecodable JUnit XML") from None


def _iter_testcases(root: ET.Element) -> Iterator[ET.Element]:
    """Yield test cases in document order, rejecting misplaced elements."""
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitError("root element must be <testsuites> or <testsuite>")
    stack = [(root, "")]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if (
            (tag == "testsuites" and parent)
            or (tag == "testsuite" and parent not in ("", "testsuites", "testsuite"))
            or (tag == "testcase" and parent != "testsuite")
        ):
            raise JUnitError(f"misplaced <{tag}> element")
        if tag == "testcase":
            yield element
        stack.extend((child, tag) for child in reversed(element))


def _duration(value: str | None) -> float | None:
    """Convert a ``time`` attribute to seconds; ``None`` when absent."""
    if value is None:
        return None
    text = value.strip()
    if _TIME_RE.fullmatch(text):
        seconds = float(text)
        if math.isfinite(seconds):
            return seconds
    raise JUnitError("testcase time must be a finite non-negative number")


def _case_result(element: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = element.get("name", "")
    if not name.strip():
        raise JUnitError("testcase requires a non-blank name")
    children = {_local_name(child.tag) for child in element}
    if children & {"failure", "error"}:
        status = FAILED
    elif "skipped" in children or element.get("status") == "notrun":
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        status=status,
        duration=_duration(element.get("time")),
        retried_flaky=bool(children & {"flakyFailure", "flakyError"}),
    )


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Merge two entries for the same test in the same run."""
    statuses = {first.status, second.status}
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(
        classname=first.classname,
        name=first.name,
        status=next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses),
        duration=max(durations, default=None),
        retried_flaky=(
            first.retried_flaky
            or second.retried_flaky
            or {PASSED, FAILED} <= statuses
        ),
    )


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one run into merged results sorted by ``(classname, name)``.

    A well-formed suite with no test cases yields an empty tuple; an empty or
    blank document is an error.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        JUnitError: if it is empty, malformed, declares a DOCTYPE, has an
            unexpected root or misplaced element, a blank test name or an
            invalid ``time``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    results: dict[tuple[str, str], CaseResult] = {}
    for element in _iter_testcases(_load_root(document)):
        case = _case_result(element)
        key = (case.classname, case.name)
        results[key] = _merge(results[key], case) if key in results else case
    return tuple(results[key] for key in sorted(results))


def _triage(history: list[CaseResult]) -> TestTriage:
    """Summarise a history containing at least one pass or failure."""
    observed = [case for case in history if case.status != SKIPPED]
    statuses = [case.status for case in observed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(a != b for a, b in zip(statuses, statuses[1:]))
    retries = sum(case.retried_flaky for case in observed)
    flakiness = Fraction(0)
    if not retries and not failed:
        category = STABLE_PASS
    elif not retries and not passed:
        category = STABLE_FAIL
    elif not retries and transitions == 1 and statuses[-1] == FAILED:
        category = NEWLY_REGRESSED
    else:
        category = FLAKY
        flakiness = Fraction(transitions + retries, len(observed))
    durations = sorted(c.duration for c in observed if c.duration is not None)
    p95 = durations[(95 * len(durations) + 99) // 100 - 1] if durations else None
    return TestTriage(
        classname=history[0].classname,
        name=history[0].name,
        category=category,
        passed=passed,
        failed=failed,
        skipped=len(history) - len(observed),
        pass_rate=Fraction(passed, len(observed)),
        flakiness=flakiness,
        duration_p95=p95,
    )


def classify_runs(runs: list[str | bytes] | tuple[str | bytes, ...]) -> TriageReport:
    """Aggregate ordered runs (oldest first) into a ranked triage report.

    Rows are ordered by flakiness (descending), failure count (descending),
    then classname and name.  Runs whose suites are empty are allowed; an empty
    ``runs`` sequence is an error.

    Raises:
        TypeError: if ``runs`` is not a list or tuple, or an item is not
            ``str`` or ``bytes``.
        ValueError: if ``runs`` is empty.
        JUnitError: if a run is invalid (see :func:`parse_junit_xml`); the
            message starts with the 1-based run number.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError(f"runs must be a list or tuple, not {type(runs).__name__}")
    if not runs:
        raise ValueError("runs must contain at least one JUnit XML document")
    histories: dict[tuple[str, str], list[CaseResult]] = {}
    for number, document in enumerate(runs, start=1):
        try:
            cases = parse_junit_xml(document)
        except TypeError as exc:
            raise TypeError(f"run {number}: {exc}") from None
        except JUnitError as exc:
            raise JUnitError(f"run {number}: {exc}") from None
        for case in cases:
            histories.setdefault((case.classname, case.name), []).append(case)

    tests: list[TestTriage] = []
    skipped_only: list[tuple[str, str]] = []
    for key in sorted(histories):
        history = histories[key]
        if all(case.status == SKIPPED for case in history):
            skipped_only.append(key)
        else:
            tests.append(_triage(history))
    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.classname, t.name))
    return TriageReport(len(runs), tuple(tests), tuple(skipped_only))


def _ratio(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(runs: list[str | bytes] | tuple[str | bytes, ...]) -> str:
    """Render the triage of ``runs`` as JSON with sorted keys and a newline.

    ``tests`` is in rank order; ratios are exact ``"numerator/denominator"``
    strings and a missing p95 is ``null``.  Arguments and errors are those of
    :func:`classify_runs`.
    """
    report = classify_runs(runs)
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": t.classname,
                "name": t.name,
                "category": t.category,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": _ratio(t.pass_rate),
                "flakiness": _ratio(t.flakiness),
                "duration_p95": t.duration_p95,
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe for one Markdown table cell."""
    printable = "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
        for c in text
    )
    escaped = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", printable)
    return escaped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_markdown(runs: list[str | bytes] | tuple[str | bytes, ...]) -> str:
    """Render the triage of ``runs`` as ranked Markdown tables.

    Arguments and errors are those of :func:`classify_runs`.
    """
    report = classify_runs(runs)
    lines = ["# Flaky test triage", "", f"Runs analyzed: {report.run_count}", ""]
    if report.tests:
        lines += [
            "| Rank | Class | Test | Category | Flakiness | Failures | Passes "
            "| Skips | Pass rate | p95 (s) |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, t in enumerate(report.tests, start=1):
            p95 = "n/a" if t.duration_p95 is None else repr(t.duration_p95)
            lines.append(
                f"| {rank} | {_cell(t.classname)} | {_cell(t.name)} "
                f"| {t.category} | {_ratio(t.flakiness)} | {t.failed} "
                f"| {t.passed} | {t.skipped} | {_ratio(t.pass_rate)} | {p95} |"
            )
    else:
        lines.append("No passed or failed tests.")
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test |", "| --- | --- |"]
        lines += [f"| {_cell(c)} | {_cell(n)} |" for c, n in report.skipped_only]
    return "\n".join(lines) + "\n"

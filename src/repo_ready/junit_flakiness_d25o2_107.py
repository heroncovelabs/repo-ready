"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

:func:`analyze_junit_runs` takes one JUnit XML document per run, oldest first,
and classifies every test case (``classname.name``) from its executed runs:

- ``flaky``: passed and failed within a single run (duplicate ``<testcase>``
  entries, or Surefire ``<flakyFailure>``/``<flakyError>`` reruns), or has
  mixed results across runs that are not a clean regression;
- ``newly_regressed``: passed in every earlier run, then failed in every run
  since (at least one pass followed by at least one failure);
- ``stable_fail``: failed in every executed run;
- ``stable_pass``: passed in every executed run;
- ``not_run``: only ever skipped, so there is no evidence either way.

Skipped results and runs that do not contain a test are ignored when
classifying.  A run passes a test only if every executed attempt passed.  A
test that failed and was then fixed is reported as ``flaky``, because the
reports alone cannot tell a fix from an intermittent failure.

The pass rate is the exact fraction ``passed / executed`` runs.  The flakiness
score is zero unless the test is flaky, in which case it is the exact fraction
``(flips + mixed) / (executed - 1 + mixed)``, where ``flips`` counts changes of
result between consecutive executed runs and ``mixed`` counts runs holding
both a pass and a failure.  The duration p95 uses the nearest-rank method over
all timed, non-skipped attempts, so it is always an observed value.

Tests are ranked by descending flakiness score, then descending failed runs,
then identifier.  Documents declaring a DOCTYPE or an entity are rejected, and
failure messages and captured output are never retained.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NOT_RUN = "not_run"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

# Per-run symbols used in ``TestTriage.history``.
RUN_PASSED = "P"
RUN_FAILED = "F"
RUN_MIXED = "M"
RUN_SKIPPED = "S"
RUN_ABSENT = "-"

_FAILURE_TAGS = frozenset({"failure", "error"})
_FLAKY_TAGS = frozenset({"flakyFailure", "flakyError"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


@dataclass(frozen=True)
class Attempt:
    """One ``<testcase>`` result; a Surefire flaky rerun yields two."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated result of one test over all runs.

    ``history`` holds one symbol per run, in run order.  ``passed``, ``failed``
    and ``skipped`` count runs, not attempts.  ``pass_rate`` is ``None`` when
    the test never executed, and ``p95_s`` is ``None`` when it was never timed.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flakiness: Fraction
    p95_s: float | None


class _ForbiddenDeclaration(ValueError):
    """Raised when a document declares a DOCTYPE or an entity."""


def _reject_declaration(*_args: object) -> None:
    raise _ForbiddenDeclaration("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")


def _parse_document(document: str | bytes) -> ET.Element:
    """Parse one report, refusing declarations before building any tree.

    The check uses expat's own events rather than a text search, so it holds
    for every encoding and ignores look-alike text in comments and CDATA.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("JUnit XML must be str or bytes")
    if isinstance(document, str):
        document = document.removeprefix("\ufeff")
    checker = expat.ParserCreate()
    checker.StartDoctypeDeclHandler = _reject_declaration
    checker.EntityDeclHandler = _reject_declaration
    try:
        checker.Parse(document, True)
        root = ET.fromstring(document)
    except _ForbiddenDeclaration:
        raise
    except (expat.ExpatError, ET.ParseError, LookupError, ValueError):
        # Parser messages can echo document content, so they are not chained.
        raise ValueError("malformed JUnit XML") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return root


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("testcase time must be a finite non-negative number")
    return seconds + 0.0 if seconds else 0.0  # normalise -0.0


def parse_junit_run(document: str | bytes) -> tuple[Attempt, ...]:
    """Return the attempts in one JUnit XML report, in document order.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        ValueError: if it is empty or malformed, declares a DOCTYPE or entity,
            is not a JUnit report or has an invalid ``time``.
    """
    attempts: list[Attempt] = []
    for element in _parse_document(document).iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        children = {_local_name(child.tag) for child in element}
        if children & _FAILURE_TAGS:
            status = FAILED
        elif SKIPPED in children:
            status = SKIPPED
        else:
            status = PASSED
        duration = _duration(element.get("time"))
        attempts.append(Attempt(identifier, status, duration))
        if status == PASSED and children & _FLAKY_TAGS:
            # The earlier failed rerun; its duration is not the testcase's.
            attempts.append(Attempt(identifier, FAILED, None))
    return tuple(attempts)


def _run_symbol(statuses: set[str]) -> str:
    if PASSED in statuses and FAILED in statuses:
        return RUN_MIXED
    if FAILED in statuses:
        return RUN_FAILED
    if PASSED in statuses:
        return RUN_PASSED
    return RUN_SKIPPED


def _triage(identifier: str, history: str, durations: list[float]) -> TestTriage:
    executed = [symbol for symbol in history if symbol in (RUN_PASSED, RUN_FAILED, RUN_MIXED)]
    passed = executed.count(RUN_PASSED)
    mixed = executed.count(RUN_MIXED)
    failed = len(executed) - passed
    # A mixed run counts as a failed result when looking for flips.
    results = [symbol == RUN_PASSED for symbol in executed]
    flips = sum(before != after for before, after in zip(results, results[1:]))

    if not executed:
        classification = NOT_RUN
    elif mixed:
        classification = FLAKY
    elif not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif flips == 1 and results[0]:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flakiness = Fraction(0)
    if classification == FLAKY:
        flakiness = Fraction(flips + mixed, len(executed) - 1 + mixed)

    p95 = None
    if durations:
        rank = (95 * len(durations) + 99) // 100  # ceil(0.95 * n) without floats
        p95 = sorted(durations)[rank - 1]

    return TestTriage(
        identifier=identifier,
        classification=classification,
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(RUN_SKIPPED),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        flakiness=flakiness,
        p95_s=p95,
    )


def analyze_junit_runs(documents: Sequence[str | bytes]) -> tuple[TestTriage, ...]:
    """Classify every test across JUnit reports given in run order, oldest first.

    Returns the tests ranked as described in the module docstring.  Any invalid
    report fails the whole analysis; see :func:`parse_junit_run`.

    Raises:
        TypeError: if ``documents`` is a single report rather than a sequence.
        ValueError: if a report is invalid; the message names its position.
    """
    if isinstance(documents, (str, bytes)):
        raise TypeError("documents must be a sequence of reports, one per run")

    runs: list[dict[str, set[str]]] = []
    durations: dict[str, list[float]] = {}
    for number, document in enumerate(documents, start=1):
        try:
            attempts = parse_junit_run(document)
        except ValueError as exc:
            raise ValueError(f"run {number}: {exc}") from None
        statuses: dict[str, set[str]] = {}
        for attempt in attempts:
            statuses.setdefault(attempt.identifier, set()).add(attempt.status)
            timed = durations.setdefault(attempt.identifier, [])
            if attempt.status != SKIPPED and attempt.duration_s is not None:
                timed.append(attempt.duration_s)
        runs.append(statuses)

    results = [
        _triage(
            identifier,
            "".join(
                _run_symbol(run[identifier]) if identifier in run else RUN_ABSENT
                for run in runs
            ),
            timed,
        )
        for identifier, timed in durations.items()
    ]
    results.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return tuple(results)


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(results: Sequence[TestTriage]) -> str:
    """Render ranked results as deterministic JSON with sorted keys.

    Fractions are written as ``"numerator/denominator"`` strings to stay exact.
    """
    tests = [
        {
            "classification": test.classification,
            "failed": test.failed,
            "flakiness": _fraction_text(test.flakiness),
            "history": test.history,
            "p95_s": test.p95_s,
            "pass_rate": None if test.pass_rate is None else _fraction_text(test.pass_rate),
            "passed": test.passed,
            "skipped": test.skipped,
            "test": test.identifier,
        }
        for test in results
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Keep an untrusted identifier inert and inside one table cell."""
    text = "".join(char if char.isprintable() else " " for char in text)
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("@", "&#64;")  # do not notify anyone from a PR comment


def render_markdown(results: Sequence[TestTriage]) -> str:
    """Render ranked results as a deterministic Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Flakiness | Failed | Pass rate | Skipped "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(results, start=1):
        executed = test.passed + test.failed
        cells = (
            str(rank),
            _markdown_cell(test.identifier),
            test.classification,
            _fraction_text(test.flakiness),
            str(test.failed),
            f"{test.passed}/{executed}" if executed else "n/a",
            str(test.skipped),
            "n/a" if test.p95_s is None else str(test.p95_s),
            f"`{test.history}`",
        )
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"

"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into per-test outcomes and durations; :func:`aggregate_runs` folds an ordered
sequence of runs (oldest first) into a :class:`FlakinessReport` that
classifies every executed test as one of:

``stable_pass``
    executed in every run it appeared in and always passed.
``stable_fail``
    executed in every run it appeared in and always failed.
``newly_regressed``
    passed in one or more earlier runs, then failed in every run since, with
    exactly one transition and a failing latest run.
``flaky``
    any other mixed history of passes and failures.

Skipped runs do not count toward the pass rate or the transitions.  A test
that was only ever skipped is not classified; it is listed in
``skipped_only`` instead.

XML is parsed with :mod:`xml.etree.ElementTree` through an
:class:`~xml.etree.ElementTree.XMLParser` whose target rejects the
``doctype`` event.  The parser itself therefore refuses every DOCTYPE (the
only place entities can be declared), whatever the encoding: UTF-8, UTF-16
with a byte order mark, or UTF-16 without one, which expat detects on its
own.  Error messages never include document content.

Reports are ranked by flip rate (how often consecutive executed results
differ), then by failure count, then by identifier.  Output is deterministic:
the same runs always produce the same JSON and Markdown bytes.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class _DoctypeRejectedError(Exception):
    """Raised by the parser target when the document declares a DOCTYPE."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts parsing at the first DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: ANN001 - expat callback
        raise _DoctypeRejectedError


@dataclass(frozen=True)
class RunCase:
    """One ``<testcase>`` from one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when the
    attribute is missing or not a finite non-negative number.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history and classification of one test across runs."""

    identifier: str
    classification: str
    history: tuple[str, ...]  # executed statuses only, oldest first
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float  # passed_runs / executed_runs, exact ratio of counts
    flip_rate: float  # transitions / (executed_runs - 1), 0.0 if one run
    duration_p95: float | None  # nearest-rank p95 of recorded durations

    @property
    def sort_key(self) -> tuple[Fraction, int, str]:
        """Ranking key: most flaky first, then most failures, then name."""
        flip = (
            Fraction(_transitions(self.history), self.executed_runs - 1)
            if self.executed_runs > 1
            else Fraction(0)
        )
        return (-flip, -self.failed_runs, self.identifier)


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across the ordered runs."""

    runs: int
    tests: tuple[TestTriage, ...]  # ranked, most flaky / failing first
    skipped_only: tuple[str, ...]  # sorted identifiers that never executed

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, all categories present."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_from_element(element: ET.Element) -> RunCase:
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
    return RunCase(
        identifier=identifier,
        status=status,
        duration=_duration(element.get("time")),
    )


def parse_junit_run(xml_data: str | bytes) -> tuple[RunCase, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    ``xml_data`` may be ``str`` or ``bytes``; bytes are handed to the parser
    unchanged so its own encoding detection applies.  Empty or
    whitespace-only input and suites without ``<testcase>`` elements yield
    an empty tuple.

    Raises:
        TypeError: if ``xml_data`` is neither ``str`` nor ``bytes``.
        ValueError: if the document contains a DOCTYPE (and so possibly
            ENTITY declarations) or is not well-formed XML.
    """
    if isinstance(xml_data, (bytes, bytearray)):
        data: str | bytes = bytes(xml_data)
    elif isinstance(xml_data, str):
        data = xml_data
    else:
        raise TypeError("xml_data must be str or bytes")
    if not data.strip():
        return ()

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except _DoctypeRejectedError:
        raise ValueError(
            "JUnit XML with a DOCTYPE declaration (entities) is rejected"
        ) from None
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


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile: an actual observed value, no interpolation."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _transitions(history: tuple[str, ...]) -> int:
    return sum(1 for before, after in zip(history, history[1:]) if before != after)


def _classify(history: tuple[str, ...]) -> str:
    if all(status == PASSED for status in history):
        return STABLE_PASS
    if all(status == FAILED for status in history):
        return STABLE_FAIL
    if (
        len(history) > 1
        and history[0] == PASSED
        and history[-1] == FAILED
        and _transitions(history) == 1
    ):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Iterable[str | bytes]) -> FlakinessReport:
    """Classify tests across CI runs given oldest first.

    Within one run a test seen several times counts as failed if any
    occurrence failed, otherwise passed if any occurrence passed, otherwise
    skipped.  A test absent from a run contributes nothing for that run.

    Raises:
        TypeError, ValueError: as for :func:`parse_junit_run`.
    """
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    run_count = 0

    for xml_data in runs:
        run_count += 1
        # Worst outcome wins within a run: failed > passed > skipped.
        combined: dict[str, str] = {}
        for case in parse_junit_run(xml_data):
            current = combined.get(case.identifier)
            if current is None or _RANK[case.status] > _RANK[current]:
                combined[case.identifier] = case.status
            if case.status != SKIPPED and case.duration is not None:
                durations.setdefault(case.identifier, []).append(case.duration)
        for identifier, status in combined.items():
            history.setdefault(identifier, []).append(status)

    tests: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        all_statuses = history[identifier]
        statuses = tuple(s for s in all_statuses if s != SKIPPED)
        if not statuses:
            skipped_only.append(identifier)
            continue
        executed = len(statuses)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        flip = _transitions(statuses) / (executed - 1) if executed > 1 else 0.0
        tests.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(statuses),
                history=statuses,
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(all_statuses) - executed,
                pass_rate=passed / executed,
                flip_rate=flip,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    tests.sort(key=lambda test: test.sort_key)
    return FlakinessReport(
        runs=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-data view of a report; tests stay in ranked order."""
    return {
        "runs": report.runs,
        "counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "history": "".join(status[0].upper() for status in test.history),
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "flip_rate": test.flip_rate,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted object keys, fixed indentation, trailing newline."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage: a count summary and a ranked table of classified tests."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    counts = report.counts()
    for name in CLASSIFICATIONS:
        lines.append(f"| {name} | {counts[name]} |")
    lines += [
        "",
        "| Rank | Test | Classification | History | Runs | Passed | Failed "
        "| Skipped | Pass rate | Flip rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "" if test.duration_p95 is None else repr(test.duration_p95)
        history = "".join(status[0].upper() for status in test.history)
        lines.append(
            "| "
            + " | ".join(
                _md_cell(v)
                for v in (
                    rank,
                    test.identifier,
                    test.classification,
                    history,
                    test.executed_runs,
                    test.passed_runs,
                    test.failed_runs,
                    test.skipped_runs,
                    repr(test.pass_rate),
                    repr(test.flip_rate),
                    p95,
                )
            )
            + " |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"

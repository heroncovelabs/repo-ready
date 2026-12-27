"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``analyze_junit_runs`` takes the JUnit XML documents of several CI runs, given
oldest first, and classifies every test seen in them as one of:

``stable_pass``
    every executed run passed;
``stable_fail``
    every executed run failed;
``newly_regressed``
    the test passed in one or more runs and then failed in every later
    executed run (a single pass-to-fail transition that never recovered);
``flaky``
    any other mixture of passes and failures.

Skipped outcomes are not executed and do not count towards the pass rate.  A
test whose every outcome is skipped is not classified; it is listed in
``FlakinessReport.skipped_only`` instead.

XML is parsed with :mod:`xml.etree.ElementTree` through an
:class:`~xml.etree.ElementTree.XMLParser` whose target raises from its
``doctype()`` hook.  Expat only reports a DOCTYPE through that hook, and it
detects the encoding itself (UTF-8, UTF-16 with or without a byte order mark),
so the rejection does not depend on a text search of the input.  Because
entities can only be declared inside a DOCTYPE, rejecting every DOCTYPE
rejects every entity payload.  Error messages never echo document content.

Output is deterministic: tests are sorted by identifier, ranking ties are
broken by identifier, JSON uses sorted keys and Markdown rows follow the
ranking.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class DoctypeRejectedError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (and so any entity)."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE hook of the XML parser."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError(
            "JUnit XML with a DOCTYPE or entity declaration is not supported"
        )


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` outcome from a single run.

    ``duration_s`` is ``None`` when the ``time`` attribute is missing or is not
    a finite, non-negative number.
    """

    identifier: str
    status: str
    duration_s: float | None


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


def _case(element: ET.Element) -> JUnitCase:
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
    return JUnitCase(
        identifier=identifier,
        status=status,
        duration_s=_duration(element.get("time")),
    )


def parse_junit_run(document: str | bytes | bytearray) -> tuple[JUnitCase, ...]:
    """Return the ``<testcase>`` outcomes of one JUnit XML document, in order.

    Every ``<testcase>`` at any depth is counted and XML namespaces are ignored.
    Empty or whitespace-only input is an empty run with no cases.

    Raises:
        TypeError: if ``document`` is not text or bytes.
        DoctypeRejectedError: if the document contains a DOCTYPE, which is how
            entity declarations are made.  Rejected before any element is read.
        ValueError: if the document is not well-formed XML.  The message gives
            only the position of the error.
    """
    if isinstance(document, (bytearray, memoryview)):
        document = bytes(document)
    if not isinstance(document, (str, bytes)):
        raise TypeError("JUnit document must be str or bytes")
    if not document.strip():
        return ()

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except DoctypeRejectedError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def classify(statuses: Sequence[str]) -> str | None:
    """Classify executed outcomes given oldest first.

    ``statuses`` holds only :data:`PASSED` and :data:`FAILED` values.  Returns
    ``None`` for an empty sequence.
    """
    if not statuses:
        return None
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    # passes followed by failures to the end: a single, unrecovered regression.
    first_fail = statuses.index(FAILED)
    if statuses[0] == PASSED and all(s == FAILED for s in statuses[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear-interpolation percentile (``fraction`` in 0..1); ``None`` if empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * weight)


@dataclass(frozen=True)
class TestFlakiness:
    """Cross-run statistics and classification for one test identifier.

    ``pass_rate`` is ``passed / executed`` and ``flakiness`` is
    ``min(passed, failed) / executed``; both are exact ratios of the counts.
    ``duration_p95_s`` is taken over every run in which the test reported a
    valid ``time``.
    """

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95_s: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_junit_runs`."""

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

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form with tests sorted by identifier."""
        return {
            "run_count": self.run_count,
            "tests": [
                {
                    "identifier": t.identifier,
                    "classification": t.classification,
                    "runs": t.runs,
                    "executed": t.executed,
                    "passed": t.passed,
                    "failed": t.failed,
                    "skipped": t.skipped,
                    "pass_rate": t.pass_rate,
                    "flakiness": t.flakiness,
                    "duration_p95_s": t.duration_p95_s,
                }
                for t in sorted(self.tests, key=lambda t: t.identifier)
            ],
            "skipped_only": sorted(self.skipped_only),
        }

    def to_json(self) -> str:
        """Deterministic JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Triage table ranked by flakiness and failure count."""
        lines = [
            "# Flaky-test triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
            "| Rank | Test | Classification | Executed | Passed | Failed | "
            "Skipped | Pass rate | Flakiness | Duration p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, t in enumerate(self.ranked(), start=1):
            p95 = "" if t.duration_p95_s is None else f"{t.duration_p95_s:.3f}"
            lines.append(
                f"| {rank} | {_cell(t.identifier)} | {t.classification} | "
                f"{t.executed} | {t.passed} | {t.failed} | {t.skipped} | "
                f"{t.pass_rate:.4f} | {t.flakiness:.4f} | {p95} |"
            )
        if self.skipped_only:
            lines += ["", "## Skipped in every run", ""]
            lines += [f"- {_cell(name)}" for name in sorted(self.skipped_only)]
        return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def analyze_junit_runs(
    documents: Sequence[str | bytes | bytearray],
) -> FlakinessReport:
    """Classify tests across ``documents``, one JUnit XML report per CI run.

    ``documents`` must be ordered oldest first; the order defines transitions.
    A test absent from a run contributes nothing for that run.  Duplicate
    ``<testcase>`` entries for one identifier in one run are each counted.

    Raises the same errors as :func:`parse_junit_run`, and ``TypeError`` if
    ``documents`` is a string or bytes rather than a sequence of documents.
    """
    if isinstance(documents, (str, bytes, bytearray)) or not isinstance(
        documents, Sequence
    ):
        raise TypeError("documents must be a sequence of JUnit XML documents")

    outcomes: dict[str, list[JUnitCase]] = {}
    for document in documents:
        for case in parse_junit_run(document):
            outcomes.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(outcomes):
        cases = outcomes[identifier]
        statuses = [c.status for c in cases if c.status != SKIPPED]
        skipped = len(cases) - len(statuses)
        if not statuses:
            skipped_only.append(identifier)
            continue
        executed = len(statuses)
        passed = statuses.count(PASSED)
        failed = executed - passed
        durations = [c.duration_s for c in cases if c.duration_s is not None]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=classify(statuses) or FLAKY,
                runs=len(cases),
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=passed / executed,
                flakiness=min(passed, failed) / executed,
                duration_p95_s=percentile(durations, 0.95),
            )
        )

    return FlakinessReport(
        run_count=len(documents),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )

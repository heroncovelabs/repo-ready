"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into per-test outcomes with durations, and :func:`classify_runs` folds an
ordered sequence of runs into one classification per test:

``stable_pass``
    observed at least once, passed in every observed run that did not skip it.
``stable_fail``
    failed in every observed run that did not skip it.
``newly_regressed``
    passed in at least one earlier run, then failed in the latest observed run,
    with no recovery in between (a monotone pass-to-fail transition).
``flaky``
    mixed pass and fail outcomes whose history is not a single regression.

Tests that were only ever skipped have no pass/fail evidence and are listed
separately as ``skipped_only`` instead of being classified.

XML is parsed with :mod:`xml.etree.ElementTree` through an :class:`XMLParser`
whose target refuses the DOCTYPE event.  The DOCTYPE is the only place where
entities can be declared, so the parser itself rejects any document that
carries one (including UTF-16 documents, with or without a byte order mark)
before any entity can be defined.  Malformed input and refused documents
raise :class:`ValueError` without echoing document content.

Output is deterministic: tests are ranked by flip rate, then failure count,
then identifier, and JSON uses sorted keys.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "FLAKY",
    "NEWLY_REGRESSED",
    "SKIPPED_ONLY",
    "STABLE_FAIL",
    "STABLE_PASS",
    "CaseRun",
    "FlakinessReport",
    "TestFlakiness",
    "classify_runs",
    "parse_junit_run",
    "p95",
]

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped_only"

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, NEWLY_REGRESSED, FLAKY)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class _RefuseDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D401 - expat callback
        raise ValueError("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseRun:
    """One test case outcome from one CI run."""

    identifier: str
    status: str  # PASS, FAIL or SKIP
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the ordered runs."""

    identifier: str
    classification: str
    runs_observed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flip_rate: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs_observed": self.runs_observed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": _fraction_text(self.pass_rate),
            "pass_rate_value": _round_or_none(self.pass_rate),
            "flip_rate": _fraction_text(self.flip_rate),
            "flip_rate_value": _round_or_none(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    runs: int
    tests: tuple[TestFlakiness, ...] = field(default_factory=tuple)
    skipped_only: tuple[str, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including ``skipped_only``."""
        result = {name: 0 for name in (*_CLASSIFICATIONS, SKIPPED_ONLY)}
        for test in self.tests:
            result[test.classification] += 1
        result[SKIPPED_ONLY] = len(self.skipped_only)
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "runs": self.runs,
            "counts": self.counts(),
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }

    def to_json(self) -> str:
        """Deterministic JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table, ranked by flip rate then failure count."""
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.runs}",
            "",
            "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
            "| Pass rate | Flip rate | p95 duration (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.6g}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        _md_escape(test.identifier),
                        test.classification,
                        str(test.runs_observed),
                        str(test.passed),
                        str(test.failed),
                        str(test.skipped),
                        _fraction_text(test.pass_rate),
                        _fraction_text(test.flip_rate),
                        p95,
                    ]
                )
                + " |"
            )
        if self.skipped_only:
            lines += ["", "Skipped in every run (not classified):", ""]
            lines += [f"- {_md_escape(name)}" for name in self.skipped_only]
        return "\n".join(lines) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _fraction_text(value: Fraction | None) -> str:
    if value is None:
        return ""
    return f"{value.numerator}/{value.denominator}"


def _round_or_none(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def parse_junit_run(report: str | bytes) -> tuple[CaseRun, ...]:
    """Parse one JUnit XML report into case outcomes in report order.

    ``report`` may be ``str`` or ``bytes``; bytes are handed to the parser
    unchanged so its own encoding detection (including BOM-less UTF-16) applies.
    An empty or whitespace-only report, or one with no ``<testcase>``
    elements, yields an empty tuple.

    Raises:
        TypeError: if ``report`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.
    """
    if isinstance(report, str):
        text = report.lstrip(_BOM)
        if not text.strip():
            return ()
        data: str | bytes = text
    elif isinstance(report, bytes):
        if not report.strip():
            return ()
        data = report
    else:
        raise TypeError("report must be str or bytes")

    parser = ET.XMLParser(target=_RefuseDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except ValueError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases: list[CaseRun] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        child_tags = {_local_name(child.tag) for child in element}
        if child_tags & _FAILURE_TAGS:
            status = FAIL
        elif child_tags & _SKIPPED_TAGS:
            status = SKIP
        else:
            status = PASS
        cases.append(
            CaseRun(
                identifier=identifier,
                status=status,
                duration=_parse_duration(element.get("time")),
            )
        )
    return tuple(cases)


def p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the non-skipped outcomes of one test, in run order."""
    passes = outcomes.count(PASS)
    fails = outcomes.count(FAIL)
    if fails == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    # Monotone regression: all passes come before all fails, and the test
    # ends failing, so it never recovered after failing.
    last_pass = max(i for i, s in enumerate(outcomes) if s == PASS)
    first_fail = outcomes.index(FAIL)
    if outcomes[-1] == FAIL and last_pass < first_fail:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) into a :class:`FlakinessReport`.

    Every element of ``runs`` is one JUnit XML report.  A test absent from a
    run contributes nothing for that run.  Skipped outcomes are excluded from
    classification and pass rates but counted in ``skipped``.

    Pass rate is ``passed / (passed + failed)`` as an exact fraction, or
    ``None`` when the test has no pass/fail outcome.  Flip rate is the number
    of adjacent pass/fail changes divided by the number of adjacent pairs of
    non-skipped outcomes (0 when there is at most one such outcome).
    """
    history: dict[str, list[CaseRun]] = {}
    run_count = 0
    for report in runs:
        run_count += 1
        for case in parse_junit_run(report):
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        cases = history[identifier]
        statuses = [case.status for case in cases]
        judged = [s for s in statuses if s != SKIP]
        if not judged:
            skipped_only.append(identifier)
            continue
        passed = judged.count(PASS)
        failed = judged.count(FAIL)
        pairs = len(judged) - 1
        flips = sum(1 for a, b in zip(judged, judged[1:]) if a != b)
        flip_rate = Fraction(flips, pairs) if pairs > 0 else Fraction(0)
        pass_rate = Fraction(passed, passed + failed)
        durations = [c.duration for c in cases if c.status != SKIP and c.duration is not None]
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(judged),
                runs_observed=len(cases),
                passed=passed,
                failed=failed,
                skipped=statuses.count(SKIP),
                pass_rate=pass_rate,
                flip_rate=flip_rate,
                duration_p95=p95(durations),
            )
        )

    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    return FlakinessReport(
        runs=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )

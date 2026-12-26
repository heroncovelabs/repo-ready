"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit report (a ``<testsuites>`` or
``<testsuite>`` root) with the stdlib ``xml.etree.ElementTree`` parser. Any
DOCTYPE or ENTITY declaration is rejected with ``JUnitSecurityError`` before
entities can be expanded, so entity-expansion and external-entity payloads
fail closed.

``analyze_runs`` takes the parsed results of CI runs ordered oldest first and
classifies every test that executed at least once (skipped outcomes are
counted but never treated as a pass or a failure):

- ``stable_pass``: every executed outcome passed;
- ``stable_fail``: every executed outcome failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, e.g. pass/fail/pass or a fail-to-pass recovery.

Pass rates and flip rates are exact ``Fraction`` values. Duration p95 uses the
nearest-rank method over executed outcomes. Tests that were only ever skipped
are listed separately. ``render_json`` and ``render_markdown`` emit the
report ranked by flip rate, then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_MARKUP = ("<!doctype", "<!entity")


class JUnitParseError(ValueError):
    """The input is not a well-formed JUnit XML report."""


class JUnitSecurityError(JUnitParseError):
    """The input contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseOutcome:
    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class CaseVerdict:
    test_id: str
    status: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    run_count: int
    verdicts: tuple[CaseVerdict, ...]
    skipped_only: tuple[str, ...]


class _NoDoctypeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitSecurityError(f"DOCTYPE declarations are not allowed: {name!r}")


def parse_junit_xml(data: str | bytes) -> list[CaseOutcome]:
    """Parse one JUnit XML report into outcomes in document order."""
    if isinstance(data, str):
        lowered = data.lower()
        if any(marker in lowered for marker in _FORBIDDEN_MARKUP):
            raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed")
    # The builder hook also catches declarations hidden by non-UTF-8 encodings.
    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element: {root.tag!r}")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> CaseOutcome:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    test_id = f"{classname}::{name}" if classname else name
    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseOutcome(test_id, outcome, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return value


def analyze_runs(runs: Sequence[Sequence[CaseOutcome]]) -> FlakinessReport:
    """Classify tests across CI runs ordered oldest first."""
    history: dict[str, list[CaseOutcome]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    verdicts = []
    skipped_only = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        if executed:
            verdicts.append(_build_verdict(test_id, executed, len(results) - len(executed)))
        else:
            skipped_only.append(test_id)

    verdicts.sort(key=lambda v: (-v.flip_rate, -v.failures, v.test_id))
    return FlakinessReport(len(runs), tuple(verdicts), tuple(sorted(skipped_only)))


def _build_verdict(test_id: str, executed: list[CaseOutcome], skips: int) -> CaseVerdict:
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for prev, cur in zip(outcomes, outcomes[1:]) if prev != cur)
    return CaseVerdict(
        test_id=test_id,
        status=_classify(outcomes, flips),
        passes=passes,
        failures=failures,
        skips=skips,
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        flip_rate=Fraction(flips, len(outcomes) - 1) if len(outcomes) > 1 else Fraction(0),
        duration_p95_s=_p95([r.duration_s for r in executed]),
    )


def _classify(outcomes: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if outcomes[0] == PASSED else STABLE_FAIL
    if flips == 1 and outcomes[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": v.test_id,
                "status": v.status,
                "passes": v.passes,
                "failures": v.failures,
                "skips": v.skips,
                "flips": v.flips,
                "pass_rate": float(v.pass_rate),
                "pass_rate_exact": _format_fraction(v.pass_rate),
                "flip_rate": float(v.flip_rate),
                "flip_rate_exact": _format_fraction(v.flip_rate),
                "duration_p95_s": v.duration_p95_s,
            }
            for rank, v in enumerate(report.verdicts, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Status | Pass rate | Failures | Flips | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, v in enumerate(report.verdicts, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(v.test_id)}` | {v.status} "
            f"| {_format_fraction(v.pass_rate)} ({float(v.pass_rate):.2%}) "
            f"| {v.failures} | {v.flips} | {v.skips} | {v.duration_p95_s:.3f} |"
        )
    if not report.verdicts:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_md_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"

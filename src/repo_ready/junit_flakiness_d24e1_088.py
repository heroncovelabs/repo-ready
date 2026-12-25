"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``<testsuites>`` or ``<testsuite>``).
Runs are supplied in chronological order.  Per test the outcomes are
aggregated and classified as:

* ``stable_pass``: never failed (at least one pass).
* ``stable_fail``: failed in every non-skipped run.
* ``newly_regressed``: passed earlier, then failed in the latest runs and
  stayed failing (a single pass-to-fail transition).
* ``flaky``: any other mix of passes and failures.

Skipped tests are neither passes nor failures; a test that only ever skipped
is reported as ``skipped``.  XML containing a DOCTYPE or ENTITY declaration
is rejected before parsing (fail-closed).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED = "skipped"

_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised for malformed or unsafe JUnit XML."""


def _to_bytes(xml: str | bytes) -> bytes:
    if isinstance(xml, str):
        return xml.encode("utf-8")
    return bytes(xml)


def _reject_unsafe(data: bytes) -> None:
    candidates = [data]
    # UTF-16/32 payloads would hide the markers from a byte scan.
    for enc in ("utf-16", "utf-32"):
        try:
            candidates.append(data.decode(enc).encode("utf-8"))
        except (UnicodeDecodeError, UnicodeError):
            pass
    for cand in candidates:
        if _FORBIDDEN.search(cand):
            raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")


def _duration(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        out = float(value.replace(",", ""))
    except ValueError:
        return 0.0
    if math.isnan(out) or math.isinf(out) or out < 0:
        return 0.0
    return out


def parse_junit(xml: str | bytes) -> list[dict[str, Any]]:
    """Parse one JUnit document into ``[{name, outcome, duration}]`` sorted by name."""
    data = _to_bytes(xml)
    _reject_unsafe(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    results: dict[str, dict[str, Any]] = {}
    for case in root.iter("testcase"):
        cls = case.get("classname") or ""
        name = case.get("name") or ""
        if not cls and not name:
            continue
        key = f"{cls}::{name}" if cls else name
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            outcome = FAIL
        elif "skipped" in tags:
            outcome = SKIP
        else:
            outcome = PASS
        entry = {"name": key, "outcome": outcome, "duration": _duration(case.get("time"))}
        prev = results.get(key)
        if prev is None or _severity(outcome) > _severity(prev["outcome"]):
            results[key] = entry
    return [results[k] for k in sorted(results)]


def _severity(outcome: str) -> int:
    return {SKIP: 0, PASS: 1, FAIL: 2}[outcome]


def percentile95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def classify(outcomes: Sequence[str]) -> str:
    """Classify an ordered outcome sequence (skips ignored)."""
    seq = [o for o in outcomes if o != SKIP]
    if not seq:
        return SKIPPED
    if FAIL not in seq:
        return STABLE_PASS
    if PASS not in seq:
        return STABLE_FAIL
    last_pass = max(i for i, o in enumerate(seq) if o == PASS)
    first_fail_after = last_pass + 1
    if all(o == FAIL for o in seq[first_fail_after:]) and first_fail_after < len(seq):
        # passes then a trailing failure streak: a single transition
        if all(o == PASS for o in seq[:first_fail_after]):
            return NEWLY_REGRESSED
    return FLAKY


def analyze(runs: Iterable[str | bytes]) -> dict[str, Any]:
    """Aggregate ordered runs into a deterministic report dict."""
    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        parsed = parse_junit(run)
        seen = set()
        for item in parsed:
            seen.add(item["name"])
            history.setdefault(item["name"], [None] * (run_count - 1))  # type: ignore[list-item]
            history[item["name"]].append(item["outcome"])
            if item["outcome"] != SKIP:
                durations.setdefault(item["name"], []).append(item["duration"])
        for name, hist in history.items():
            if name not in seen:
                hist.append(None)  # type: ignore[arg-type]
    tests = []
    for name in sorted(history):
        hist = [o for o in history[name] if o is not None]
        passes = hist.count(PASS)
        fails = hist.count(FAIL)
        skips = hist.count(SKIP)
        executed = passes + fails
        rate = Fraction(passes, executed) if executed else Fraction(0)
        flakiness = _flakiness(hist)
        tests.append(
            {
                "name": name,
                "classification": classify(hist),
                "runs": len(hist),
                "passes": passes,
                "failures": fails,
                "skipped": skips,
                "pass_rate": f"{passes}/{executed}" if executed else "n/a",
                "pass_rate_value": round(float(rate), 6),
                "flip_count": flakiness,
                "duration_p95": round(percentile95(durations.get(name, [])), 6),
            }
        )
    tests.sort(key=lambda t: (-t["flip_count"], -t["failures"], t["name"]))
    counts = {c: 0 for c in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED)}
    for t in tests:
        counts[t["classification"]] += 1
    return {"run_count": run_count, "summary": counts, "tests": tests}


def _flakiness(hist: Sequence[str]) -> int:
    """Number of pass<->fail transitions (skips ignored)."""
    seq = [o for o in hist if o != SKIP]
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report['run_count']}",
        "",
        "| Test | Class | Pass rate | Failures | Flips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in report["tests"]:
        lines.append(
            f"| {_cell(t['name'])} | {t['classification']} | {t['pass_rate']} "
            f"| {t['failures']} | {t['flip_count']} | {t['duration_p95']:.3f} |"
        )
    return "\n".join(lines) + "\n"

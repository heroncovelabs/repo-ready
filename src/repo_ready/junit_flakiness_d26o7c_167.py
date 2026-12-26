"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Runs are given oldest first.  Skipped results are not executions: they are
counted but ignored for pass rates and classification.  Classes:

* ``stable_pass``: every executed result passed (or nothing executed).
* ``stable_fail``: every executed result failed.
* ``newly_regressed``: earlier executions passed, the latest one failed and
  there is exactly one pass-to-fail transition.
* ``flaky``: any other mix of passes and failures.

Any document containing a DOCTYPE or ENTITY declaration is rejected.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from xml.parsers import expat
from collections.abc import Sequence
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"



def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse_junit_run(xml_text: str) -> dict[str, tuple[str, float]]:
    """Parse one JUnit document into ``{test id: (status, duration_s)}``.

    Raises:
        TypeError: if ``xml_text`` is not a str.
        ValueError: on DOCTYPE/ENTITY declarations or malformed XML/times.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip("\ufeff")
    if not text.strip():
        return {}

    def _reject(*_args: object) -> None:
        raise ValueError("DOCTYPE/ENTITY declarations are not supported")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _reject
    scanner.EntityDeclHandler = _reject
    try:
        scanner.Parse(text.encode("utf-8"), True)
        root = ET.fromstring(text)
    except (expat.ExpatError, ET.ParseError, UnicodeEncodeError):
        raise ValueError("malformed JUnit XML") from None
    if _local(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be testsuites or testsuite")

    result: dict[str, tuple[str, float]] = {}
    for el in root.iter():
        if _local(el.tag) != "testcase":
            continue
        name = (el.get("name") or "").strip()
        cls = (el.get("classname") or "").strip()
        if not name:
            raise ValueError("testcase is missing a name attribute")
        ident = f"{cls}.{name}" if cls else name
        tags = {_local(c.tag) for c in el}
        if tags & {"failure", "error"}:
            status = FAILED
        elif "skipped" in tags:
            status = SKIPPED
        else:
            status = PASSED
        raw = el.get("time")
        try:
            duration = float(raw) if raw not in (None, "") else 0.0
        except ValueError:
            raise ValueError("invalid testcase time attribute") from None
        if duration != duration or duration in (float("inf"), float("-inf")) or duration < 0:
            raise ValueError("invalid testcase time attribute")
        if ident in result:
            raise ValueError("duplicate testcase id in one run")
        result[ident] = (status, duration)
    return result


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # nearest rank, 1-based
    return ordered[rank - 1]


def _classify(executed: list[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    if executed[-1] == FAILED and transitions == 1:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[str]) -> list[dict[str, object]]:
    """Classify tests across ordered runs; returns rows ranked for triage."""
    if isinstance(runs, (str, bytes)):
        raise TypeError("runs must be a sequence of XML strings")
    parsed = [parse_junit_run(r) for r in runs]
    ids = sorted({i for run in parsed for i in run})
    rows = []
    for ident in ids:
        statuses = [run[ident][0] for run in parsed if ident in run]
        executed = [s for s in statuses if s != SKIPPED]
        durations = [run[ident][1] for run in parsed if ident in run and run[ident][0] != SKIPPED]
        passes = executed.count(PASSED)
        fails = executed.count(FAILED)
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        score = Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0)
        rows.append(
            {
                "test": ident,
                "classification": _classify(executed),
                "runs_seen": len(statuses),
                "passed": passes,
                "failed": fails,
                "skipped": len(statuses) - len(executed),
                "pass_rate": f"{passes}/{len(executed)}" if executed else None,
                "pass_rate_value": round(passes / len(executed), 6) if executed else None,
                "flakiness": round(float(score), 6),
                "duration_p95_s": round(_p95(durations), 6),
                "_score": score,
            }
        )
    rows.sort(key=lambda r: (-r["_score"], -r["failed"], r["test"]))  # type: ignore[operator]
    for r in rows:
        del r["_score"]
    return rows


def to_json(rows: Sequence[dict[str, object]]) -> str:
    """Deterministic JSON (sorted keys, row order preserved)."""
    return json.dumps(list(rows), sort_keys=True, indent=2) + "\n"


def to_markdown(rows: Sequence[dict[str, object]]) -> str:
    """Markdown triage table in the given (ranked) order."""
    lines = [
        "| Test | Class | Pass rate | Failures | Skipped | Flakiness | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        test = str(r["test"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {test} | {r['classification']} | {r['pass_rate'] or 'n/a'} | "
            f"{r['failed']} | {r['skipped']} | {r['flakiness']} | {r['duration_p95_s']} |"
        )
    return "\n".join(lines) + "\n"

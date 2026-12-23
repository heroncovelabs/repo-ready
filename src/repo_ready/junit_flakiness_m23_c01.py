"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is one JUnit XML document; runs are given oldest first.  A test is
identified by ``(classname, name)``; a test case without a ``classname`` uses
the name of its enclosing suite instead.

Classification looks only at the runs in which a test passed or failed (skipped
and absent runs are not evidence):

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix, including a failure that later recovered.

Tests that were only ever skipped have no category and are listed separately.
The pass rate is the exact fraction passed/executed.  The duration p95 is the
nearest-rank 95th percentile of the recorded times of executed runs.  The
flakiness score is the share of adjacent executions that changed outcome for
``flaky`` tests, and zero for every other category.

Documents with a DOCTYPE (and therefore any ENTITY declaration) are rejected
before parsing.

Deliberate limits:

- the root must be ``<testsuites>`` or ``<testsuite>``; namespaces are ignored;
- a run split over several report files must be merged by the caller;
- duplicate cases within a run collapse to the worst outcome (failed, then
  passed, then skipped) and the longest duration;
- rerun elements such as ``<flakyFailure>`` are ignored, so only the final
  verdict of a case counts, as are suite-level errors and summary attributes;
- ``bytes`` input may be UTF-8, UTF-16 or an ASCII-compatible encoding named in
  the XML declaration; UTF-32 is not supported.
"""

from __future__ import annotations

import codecs
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_BOM = "\ufeff"
_ENCODING_RE = re.compile(
    rb"\A<\?xml\s[^>]*?\bencoding\s*=\s*[\"']([A-Za-z][A-Za-z0-9._-]*)[\"']"
)
# Plain or exponent notation, or comma-grouped thousands as some reporters emit.
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~#])")


class JUnitError(ValueError):
    """A JUnit XML document is empty, malformed or not a JUnit report."""


class UnsafeXMLError(JUnitError):
    """A document carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test in one run; ``duration`` is in seconds."""

    classname: str
    name: str
    outcome: str
    duration: float | None


def _check_name(classname: object, name: object) -> None:
    """Validate a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


@dataclass(frozen=True)
class TestTriage:
    """History of one executed test across all runs.

    ``outcomes`` has one entry per run, ``None`` where the test was absent.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, an outcome is unknown, no run
            executed the test, or the duration is negative or not finite.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str | None, ...]
    duration_p95: float | None

    def __post_init__(self) -> None:
        _check_name(self.classname, self.name)
        if not isinstance(self.outcomes, tuple):
            raise TypeError("outcomes must be a tuple")
        for outcome in self.outcomes:
            if outcome is not None and not isinstance(outcome, str):
                raise TypeError("each outcome must be a str or None")
            if outcome is not None and outcome not in _SEVERITY:
                raise ValueError("unknown outcome")
        if not self.executed:
            raise ValueError("outcomes must contain a pass or a failure")
        p95 = self.duration_p95
        if p95 is not None:
            if isinstance(p95, bool) or not isinstance(p95, (int, float)):
                raise TypeError("duration_p95 must be a number or None")
            if not math.isfinite(p95) or p95 < 0:
                raise ValueError("duration_p95 must be finite and non-negative")

    @property
    def executed(self) -> tuple[str, ...]:
        """Pass and fail outcomes in run order."""
        return tuple(o for o in self.outcomes if o in (PASSED, FAILED))

    @property
    def failures(self) -> int:
        """Number of failed runs."""
        return self.executed.count(FAILED)

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executions that passed."""
        return Fraction(self.executed.count(PASSED), len(self.executed))

    @property
    def category(self) -> str:
        """One of the four classification constants."""
        history = self.executed
        if FAILED not in history:
            return STABLE_PASS
        if PASSED not in history:
            return STABLE_FAIL
        if PASSED not in history[history.index(FAILED) :]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def flakiness(self) -> Fraction:
        """Outcome flip rate for flaky tests, otherwise zero."""
        if self.category != FLAKY:
            return Fraction(0)
        history = self.executed
        flips = sum(a != b for a, b in zip(history, history[1:]))
        return Fraction(flips, len(history) - 1)


@dataclass(frozen=True)
class TriageReport:
    """Classification of every test seen across ``run_count`` runs.

    ``skipped_only`` holds ``(classname, name)`` pairs never executed.  Both
    tuples may be empty, for runs made of empty suites.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``run_count`` is below one, a history length differs
            from it, a name is blank, or a test is listed twice.
    """

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if isinstance(self.run_count, bool) or not isinstance(self.run_count, int):
            raise TypeError("run_count must be an int")
        if self.run_count < 1:
            raise ValueError("run_count must be at least 1")
        if not isinstance(self.tests, tuple) or not isinstance(self.skipped_only, tuple):
            raise TypeError("tests and skipped_only must be tuples")
        keys: list[tuple[str, str]] = []
        for test in self.tests:
            if not isinstance(test, TestTriage):
                raise TypeError("tests must contain TestTriage items")
            if len(test.outcomes) != self.run_count:
                raise ValueError("each history must have one entry per run")
            keys.append((test.classname, test.name))
        for pair in self.skipped_only:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError("skipped_only must contain (classname, name) tuples")
            _check_name(*pair)
            keys.append(pair)
        if len(set(keys)) != len(keys):
            raise ValueError("a test is listed more than once")


def _decode(document: bytes) -> str:
    """Decode XML bytes so the prolog can be inspected as text."""
    if document.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    elif document.startswith(b"<\x00"):
        encoding = "utf-16-le"
    elif document.startswith(b"\x00<"):
        encoding = "utf-16-be"
    else:
        document = document.removeprefix(codecs.BOM_UTF8)
        match = _ENCODING_RE.match(document)
        encoding = match.group(1).decode("ascii") if match else "utf-8"
    try:
        return document.decode(encoding)
    except (LookupError, ValueError):
        raise JUnitError("JUnit XML cannot be decoded") from None


def _reject_doctype(text: str) -> None:
    """Walk the prolog and refuse any markup declaration found there.

    A DOCTYPE, the only place ENTITY declarations may live, can only occur
    before the root element.  Text inside CDATA or comments is not affected.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<!--", position):
            opener, closer = "<!--", "-->"
        elif text.startswith("<?", position):
            opener, closer = "<?", "?>"
        elif text.startswith("<!", position):
            raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
        else:
            return
        end = text.find(closer, position + len(opener))
        if end < 0:
            return  # unterminated: the XML parser reports it
        position = end + len(closer)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute; ``None`` when it is absent."""
    if value is None:
        return None
    text = value.strip()
    if _TIME_RE.fullmatch(text):
        seconds = float(text.replace(",", ""))
        if math.isfinite(seconds):
            return seconds
    raise JUnitError("testcase time must be a finite, non-negative number")


def _case(element: ET.Element, suite_name: str) -> CaseResult:
    """Read one ``<testcase>`` element."""
    name = element.get("name") or ""
    if not name.strip():
        raise JUnitError("testcase is missing a name")
    children = {_local_name(child.tag) for child in element}
    if children & {"failure", "error"}:
        outcome = FAILED
    elif "skipped" in children or element.get("status") == "notrun":
        outcome = SKIPPED
    else:
        outcome = PASSED
    classname = element.get("classname") or suite_name
    return CaseResult(classname, name, outcome, _duration(element.get("time")))


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one run's report into results sorted by ``(classname, name)``.

    An empty suite yields an empty tuple; an empty document is an error.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        UnsafeXMLError: if it declares a DOCTYPE or ENTITY.
        JUnitError: if it is empty, undecodable, not well-formed, not a JUnit
            report, or has a nameless testcase or an invalid ``time``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be str or bytes")
    text = _decode(document) if isinstance(document, bytes) else document
    text = text.removeprefix(_BOM)
    if not text.strip():
        raise JUnitError("JUnit XML document is empty")
    _reject_doctype(text)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError):
        raise JUnitError("malformed JUnit XML") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JUnitError("root element must be testsuites or testsuite")

    results: dict[tuple[str, str], CaseResult] = {}
    pending = [root]
    while pending:
        suite = pending.pop()
        for child in suite:
            tag = _local_name(child.tag)
            if tag == "testsuite":
                pending.append(child)
            elif tag == "testcase":
                if _local_name(suite.tag) != "testsuite":
                    raise JUnitError("testcase must be inside a testsuite")
                case = _case(child, suite.get("name") or "")
                key = (case.classname, case.name)
                previous = results.get(key)
                if previous is not None:
                    times = [
                        t for t in (previous.duration, case.duration) if t is not None
                    ]
                    worst = max(previous.outcome, case.outcome, key=_SEVERITY.__getitem__)
                    case = CaseResult(*key, worst, max(times, default=None))
                results[key] = case
    return tuple(results[key] for key in sorted(results))


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile, using integer arithmetic for the rank."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100
    return sorted(durations)[rank - 1]


def classify_runs(runs: list[str | bytes] | tuple[str | bytes, ...]) -> TriageReport:
    """Aggregate ordered run reports (oldest first) into a :class:`TriageReport`.

    Individual runs may hold empty suites, but ``runs`` itself may not be empty.

    Raises:
        TypeError: if ``runs`` is not a list or tuple of ``str``/``bytes``.
        ValueError: if ``runs`` is empty.
        UnsafeXMLError: if a run declares a DOCTYPE or ENTITY.
        JUnitError: if a run is not a valid JUnit report.
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    if not runs:
        raise ValueError("runs must not be empty")
    parsed: list[dict[tuple[str, str], CaseResult]] = []
    for index, document in enumerate(runs):
        try:
            cases = parse_junit_xml(document)
        except JUnitError as exc:
            raise type(exc)(f"run {index}: {exc}") from None
        parsed.append({(c.classname, c.name): c for c in cases})

    tests: list[TestTriage] = []
    skipped_only: list[tuple[str, str]] = []
    for key in sorted(set().union(*parsed)):
        history = [run.get(key) for run in parsed]
        outcomes = tuple(None if c is None else c.outcome for c in history)
        if PASSED not in outcomes and FAILED not in outcomes:
            skipped_only.append(key)
            continue
        durations = [
            c.duration
            for c in history
            if c is not None and c.outcome != SKIPPED and c.duration is not None
        ]
        tests.append(TestTriage(*key, outcomes, _p95(durations)))
    return TriageReport(len(parsed), tuple(tests), tuple(skipped_only))


def _ranked(report: TriageReport) -> list[TestTriage]:
    """Order by flakiness, then failure count (both descending), then identity."""
    if not isinstance(report, TriageReport):
        raise TypeError("report must be a TriageReport")
    return sorted(
        report.tests,
        key=lambda t: (-t.flakiness, -t.failures, t.classname, t.name),
    )


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``, keeping ``/1``."""
    return f"{value.numerator}/{value.denominator}"


def render_json(report: TriageReport) -> str:
    """Render the ranked report as JSON with sorted keys and a final newline.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    rows = [
        {
            "rank": rank,
            "classname": test.classname,
            "name": test.name,
            "category": test.category,
            "flakiness": _ratio(test.flakiness),
            "failures": test.failures,
            "executions": len(test.executed),
            "pass_rate": _ratio(test.pass_rate),
            "duration_p95": test.duration_p95,
            "outcomes": list(test.outcomes),
        }
        for rank, test in enumerate(_ranked(report), start=1)
    ]
    payload = {
        "run_count": report.run_count,
        "tests": rows,
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text safe inside one Markdown table cell."""
    text = "".join(c if c.isprintable() else " " for c in text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # "&#" cannot arise from the replacements above, so escaping "#" is safe.
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)


def render_markdown(report: TriageReport) -> str:
    """Render the ranked report as Markdown tables with a final newline.

    A report without executed tests keeps the table header and has no rows.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    ranked = _ranked(report)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Class | Test | Category | Flakiness | Failures | Pass rate "
        "| p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked, start=1):
        p95 = "-" if test.duration_p95 is None else str(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.classname)} | {_cell(test.name)} "
            f"| {test.category} | {_ratio(test.flakiness)} | {test.failures} "
            f"| {_ratio(test.pass_rate)} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped only", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in sorted(report.skipped_only)
        ]
    return "\n".join(lines) + "\n"

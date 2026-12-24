"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

``classify_runs`` takes one JUnit XML document per CI run, oldest first, and
returns a :class:`TriageReport`; ``render_json`` and ``render_markdown`` turn
it into deterministic triage tables.

Parsing uses :mod:`xml.etree.ElementTree`.  ``<!DOCTYPE`` and ``<!ENTITY``
declarations are rejected before the parser sees the document; the same text
inside comments, CDATA sections or processing instructions is ordinary data.

A test is identified by ``(classname, name)``; suite names are not part of the
identity.  Entries repeated within one run are merged (failed beats passed,
which beats skipped) and their durations summed.  A case with ``<failure>``,
``<error>``, ``<rerunFailure>`` or ``<rerunError>`` failed; one with
``<skipped>`` or ``status="notrun"`` was skipped; any other passed.  A passing
case with ``<flakyFailure>``/``<flakyError>`` (Maven Surefire reruns) is a
retried pass.

Classification uses only executed (passed or failed) runs, in order; skipped
and absent runs are ignored:

- ``newly_regressed``: no retries, and one or more passes followed only by
  failures;
- ``flaky``: any retried pass, or any other mix of passes and failures (this
  includes a failure that was later fixed);
- ``stable_pass`` / ``stable_fail``: every executed run passed / failed.

Tests that were never executed are listed separately as ``skipped_only``.

The pass rate is the exact fraction ``passed / (passed + failed)``.  The
duration p95 is the nearest-rank percentile of the per-run durations of
executed runs that report ``time``.  Flakiness is zero unless the test is
``flaky``; then it is the share of adjacent attempts whose outcome changed,
where a retried pass counts as a failed then a passed attempt.  Tests are
ranked by flakiness, then failure count (both descending), then classname and
name.

Deliberate limits: documents must be already-decoded ``str`` of at most
:data:`MAX_DOCUMENT_CHARS` characters; there may be at most :data:`MAX_RUNS`
runs; the root must be ``<testsuites>`` or ``<testsuite>`` and every
``<testcase>`` must be a direct child of a ``<testsuite>``; ``time`` is a
non-negative decimal number of seconds up to :data:`MAX_TIME_SECONDS`, at most
:data:`MAX_TIME_CHARS` characters, with at most a two-digit exponent and no
thousands separators.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_RUNS = 1000
MAX_DOCUMENT_CHARS = 10_000_000
MAX_TIME_SECONDS = 1_000_000_000
MAX_TIME_CHARS = 32

_STATUSES = (PASSED, FAILED, SKIPPED)
_CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError"})
_TIME_RE = re.compile(r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?")
_MARKUP_RE = re.compile(r"<!--|<!\[CDATA\[|<\?|<!DOCTYPE|<!ENTITY")
_CLOSERS = {"<!--": "-->", "<![CDATA[": "]]>", "<?": "?>"}
_MARKDOWN_SPECIALS = frozenset("\\`*_[]<>|&#~")
# Enough digits to add any accepted durations without rounding.
_PRECISION = 400


def _check_identity(classname: object, name: object) -> None:
    """Validate the two parts of a test identity."""
    if not isinstance(classname, str) or not isinstance(name, str):
        raise TypeError("classname and name must be str")
    if not name.strip():
        raise ValueError("test name must not be blank")


def _check_int(value: object, label: str, low: int, high: int) -> None:
    """Require a non-bool integer within ``[low, high]``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int")
    if not low <= value <= high:
        raise ValueError(f"{label} must be between {low} and {high}")


def _check_duration(value: object, label: str) -> None:
    """Require ``None`` or a finite, non-negative :class:`Decimal`."""
    if value is None:
        return
    if not isinstance(value, Decimal):
        raise TypeError(f"{label} must be a Decimal or None")
    if not value.is_finite() or value < 0:
        raise ValueError(f"{label} must be finite and non-negative")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` entry of one report.

    ``classname`` may be empty.  ``duration`` is in seconds, or ``None`` when
    not reported.  ``retried`` marks a pass that needed a rerun.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if the name is blank, the status unknown, the duration
            negative or not finite, or a non-passing case is marked retried.
    """

    classname: str
    name: str
    status: str
    duration: Decimal | None = None
    retried: bool = False

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        if not isinstance(self.status, str) or not isinstance(self.retried, bool):
            raise TypeError("status must be a str and retried a bool")
        if self.status not in _STATUSES:
            raise ValueError("unknown status")
        _check_duration(self.duration, "duration")
        if self.retried and self.status != PASSED:
            raise ValueError("only a passed case can be retried")


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history and classification of one executed test.

    ``passed``, ``failed`` and ``skipped`` count runs; ``retried`` counts the
    passed runs that needed a rerun.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is out of range or the counts contradict each
            other or the classification.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    retried: int
    flakiness: Fraction
    duration_p95: Decimal | None

    def __post_init__(self) -> None:
        _check_identity(self.classname, self.name)
        for label in ("passed", "failed", "skipped", "retried"):
            _check_int(getattr(self, label), label, 0, MAX_RUNS)
        if not isinstance(self.classification, str):
            raise TypeError("classification must be a str")
        if not isinstance(self.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        _check_duration(self.duration_p95, "duration_p95")
        if self.classification not in _CLASSIFICATIONS:
            raise ValueError("unknown classification")
        if not 0 <= self.flakiness <= 1:
            raise ValueError("flakiness must be between 0 and 1")
        if self.passed + self.failed == 0 or self.retried > self.passed:
            raise ValueError("inconsistent run counts")
        allowed = {
            STABLE_PASS: self.failed == 0 and self.retried == 0,
            STABLE_FAIL: self.passed == 0,
            NEWLY_REGRESSED: self.passed > 0 and self.failed > 0
            and self.retried == 0,
            FLAKY: self.retried > 0 or (self.passed > 0 and self.failed > 0),
        }
        if not allowed[self.classification]:
            raise ValueError("classification contradicts run counts")

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executed runs that passed."""
        return Fraction(self.passed, self.passed + self.failed)


def _rank_key(test: TestTriage) -> tuple[Fraction, int, str, str]:
    """Sort key: most flaky first, then most failures, then identity."""
    return (-test.flakiness, -test.failed, test.classname, test.name)


@dataclass(frozen=True)
class TriageReport:
    """Ranked classification of every test seen across ``runs`` CI runs.

    ``tests`` is in rank order; ``skipped_only`` holds the sorted
    ``(classname, name)`` pairs of tests that were never executed.  Both may be
    empty, as when every suite is empty.

    Raises:
        TypeError: if a field or item has the wrong type.
        ValueError: if ``runs`` is out of range, the items are unordered or
            duplicated, or a test has more outcomes than there are runs.
    """

    runs: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_int(self.runs, "runs", 1, MAX_RUNS)
        if not isinstance(self.tests, tuple) or not isinstance(
            self.skipped_only, tuple
        ):
            raise TypeError("tests and skipped_only must be tuples")
        if not all(isinstance(test, TestTriage) for test in self.tests):
            raise TypeError("tests must contain TestTriage items")
        for key in self.skipped_only:
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("skipped_only must contain (classname, name) tuples")
            _check_identity(*key)
        if list(self.tests) != sorted(self.tests, key=_rank_key):
            raise ValueError("tests must be in rank order")
        if list(self.skipped_only) != sorted(self.skipped_only):
            raise ValueError("skipped_only must be sorted")
        keys = [(test.classname, test.name) for test in self.tests]
        keys.extend(self.skipped_only)
        if len(set(keys)) != len(keys):
            raise ValueError("each test may appear only once")
        if any(t.passed + t.failed + t.skipped > self.runs for t in self.tests):
            raise ValueError("a test has more outcomes than there are runs")


def _reject_declarations(text: str) -> None:
    """Reject DOCTYPE/ENTITY markup in a single linear pass."""
    position = 0
    while (match := _MARKUP_RE.search(text, position)) is not None:
        closer = _CLOSERS.get(match.group())
        if closer is None:
            raise ValueError("DOCTYPE and ENTITY declarations are not allowed")
        end = text.find(closer, match.end())
        if end < 0:
            raise ValueError("malformed JUnit XML: unterminated markup")
        position = end + len(closer)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _duration(value: str | None) -> Decimal | None:
    """Parse a ``time`` attribute exactly."""
    if value is None:
        return None
    text = value.strip()
    if len(text) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise ValueError("testcase time must be a non-negative decimal number")
    seconds = Decimal(text)
    if seconds > MAX_TIME_SECONDS:
        raise ValueError(f"testcase time exceeds {MAX_TIME_SECONDS} seconds")
    return seconds


def _case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name")
    if name is None or not name.strip():
        raise ValueError("testcase requires a non-blank name")
    tags = {_local_name(child.tag) for child in element}
    if tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in tags or element.get("status") == "notrun":
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        status=status,
        duration=_duration(element.get("time")),
        retried=status == PASSED and bool(tags & _RETRY_TAGS),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    A document with empty suites yields ``()``.  Empty or blank text is not a
    document and is rejected.

    Raises:
        TypeError: if ``xml_text`` is not a str.
        ValueError: if the text is blank, too long, not well-formed, declares a
            DOCTYPE or ENTITY, or is not valid JUnit XML as described in the
            module docstring.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be a str, not {type(xml_text).__name__}")
    if len(xml_text) > MAX_DOCUMENT_CHARS:
        raise ValueError(f"document exceeds {MAX_DOCUMENT_CHARS} characters")
    text = xml_text.removeprefix("\ufeff")
    if not text.strip():
        raise ValueError("JUnit XML document is empty")
    _reject_declarations(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except UnicodeError:
        raise ValueError("malformed JUnit XML: invalid characters") from None

    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("root element must be <testsuites> or <testsuite>")
    cases: list[CaseResult] = []
    stack: list[tuple[ET.Element, str]] = [(root, "")]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            if parent != "testsuite":
                raise ValueError("<testcase> must be a child of <testsuite>")
            cases.append(_case(element))
        stack.extend((child, tag) for child in reversed(element))
    return tuple(cases)


def _merge_run(cases: Sequence[CaseResult]) -> dict[tuple[str, str], CaseResult]:
    """Merge the entries of one run that share an identity."""
    merged: dict[tuple[str, str], CaseResult] = {}
    for case in cases:
        key = (case.classname, case.name)
        previous = merged.get(key)
        if previous is None:
            merged[key] = case
            continue
        statuses = (previous.status, case.status)
        status = next(s for s in (FAILED, PASSED, SKIPPED) if s in statuses)
        times = [t for t in (previous.duration, case.duration) if t is not None]
        with localcontext() as context:
            context.prec = _PRECISION
            duration = sum(times, Decimal(0)) if times else None
        merged[key] = CaseResult(
            classname=case.classname,
            name=case.name,
            status=status,
            duration=duration,
            retried=status == PASSED and (previous.retried or case.retried),
        )
    return merged


def _triage(key: tuple[str, str], history: list[CaseResult]) -> TestTriage:
    """Classify one test that was executed at least once."""
    executed = [case for case in history if case.status != SKIPPED]
    outcomes = [case.status for case in executed]
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    retried = sum(case.retried for case in executed)

    if retried:
        classification = FLAKY
    elif not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif outcomes == [PASSED] * passed + [FAILED] * failed:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    flakiness = Fraction(0)
    if classification == FLAKY:
        attempts: list[str] = []
        for case in executed:
            attempts.extend((FAILED, PASSED) if case.retried else (case.status,))
        if len(attempts) > 1:
            changes = sum(a != b for a, b in zip(attempts, attempts[1:]))
            flakiness = Fraction(changes, len(attempts) - 1)

    durations = sorted(c.duration for c in executed if c.duration is not None)
    # Nearest rank: ceil(0.95 * n), in integer arithmetic.
    p95 = durations[(95 * len(durations) + 99) // 100 - 1] if durations else None
    return TestTriage(
        classname=key[0],
        name=key[1],
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(history) - len(executed),
        retried=retried,
        flakiness=flakiness,
        duration_p95=p95,
    )


def classify_runs(runs: Sequence[str]) -> TriageReport:
    """Aggregate JUnit XML documents of CI runs, ordered oldest first.

    At least one run is required; a run whose suites are empty is accepted.

    Raises:
        TypeError: if ``runs`` is not a sequence (a bare str or bytes is not
            accepted) or a run is not a str.
        ValueError: if there are no runs or more than :data:`MAX_RUNS`, or a
            document is rejected by :func:`parse_junit_xml`.  The message
            names the zero-based run index.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of str documents")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must contain between 1 and {MAX_RUNS} documents")

    histories: dict[tuple[str, str], list[CaseResult]] = {}
    for index, document in enumerate(runs):
        try:
            cases = parse_junit_xml(document)
        except TypeError as exc:
            raise TypeError(f"run {index}: {exc}") from None
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        for key, case in _merge_run(cases).items():
            histories.setdefault(key, []).append(case)

    tests: list[TestTriage] = []
    skipped_only: list[tuple[str, str]] = []
    for key, history in histories.items():
        if all(case.status == SKIPPED for case in history):
            skipped_only.append(key)
        else:
            tests.append(_triage(key, history))
    return TriageReport(
        runs=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(sorted(skipped_only)),
    )


def _fraction_text(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``, also for whole numbers."""
    return f"{value.numerator}/{value.denominator}"


def _decimal_text(value: Decimal) -> str:
    """Format a duration in plain notation without trailing zeros."""
    text = format(value.copy_abs(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _check_report(report: object) -> None:
    """Require a :class:`TriageReport`."""
    if not isinstance(report, TriageReport):
        raise TypeError(f"report must be a TriageReport, not {type(report).__name__}")


def render_json(report: TriageReport) -> str:
    """Render a report as deterministic JSON with sorted keys.

    ``tests`` is in rank order.  ``pass_rate`` and ``flakiness`` are exact
    ``"n/d"`` strings; ``duration_p95`` is a decimal string of seconds or null.
    A report without tests is valid.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    _check_report(report)
    payload = {
        "runs": report.runs,
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "retried": test.retried,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": None
                if test.duration_p95 is None
                else _decimal_text(test.duration_p95),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in report.skipped_only
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make untrusted text safe inside a Markdown table cell or list item."""
    visible = "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)
    return "".join(f"\\{c}" if c in _MARKDOWN_SPECIALS else c for c in visible)


def render_markdown(report: TriageReport) -> str:
    """Render a report as a ranked Markdown triage table.

    Skipped-only tests follow in their own table.  A report without tests
    yields the header rows only.

    Raises:
        TypeError: if ``report`` is not a :class:`TriageReport`.
    """
    _check_report(report)
    lines = [
        f"# Flaky test triage ({report.runs} runs)",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failed | Passed "
        "| Skipped | Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else _decimal_text(test.duration_p95)
        cells = (
            str(rank),
            _cell(test.classname),
            _cell(test.name),
            test.classification,
            _fraction_text(test.flakiness),
            str(test.failed),
            str(test.passed),
            str(test.skipped),
            _fraction_text(test.pass_rate),
            p95,
        )
        lines.append(f"| {' | '.join(cells)} |")
    if report.skipped_only:
        lines.extend(["", "## Skipped only", "", "| Class | Test |", "| --- | --- |"])
        lines.extend(
            f"| {_cell(classname)} | {_cell(name)} |"
            for classname, name in report.skipped_only
        )
    return "\n".join(lines) + "\n"

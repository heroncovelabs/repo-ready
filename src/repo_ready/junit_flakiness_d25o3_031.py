"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

Call :func:`analyze_runs` with one JUnit XML document per CI run, oldest first,
then :func:`render_json` or :func:`render_markdown` on the result.

Format handled
    A ``<testsuites>`` or ``<testsuite>`` root, arbitrarily nested suites,
    XML namespaces, any encoding the XML parser understands (for ``bytes``),
    ``<failure>``/``<error>``/``<skipped>`` children, GoogleTest's
    ``status``/``result`` skip attributes and the Maven Surefire rerun elements
    (``flakyFailure``, ``flakyError``, ``rerunFailure``, ``rerunError``).
    Documents with a DOCTYPE (the only place an ENTITY can be declared) are
    rejected.

Aggregation
    A test is identified by ``(classname, name)``; suite names are ignored so
    that re-sharding does not split its history.  Every execution is an
    *attempt*: repeated ``<testcase>`` elements and Surefire reruns each count.
    Skipped cases are not attempts.  With at least one attempt a test is:

    - ``stable_pass``: every attempt passed;
    - ``stable_fail``: every attempt failed;
    - ``newly_regressed``: passes followed only by failures, with no run that
      both passed and failed;
    - ``flaky``: any other mix.

    Tests that were only ever skipped have no pass rate and are listed
    separately in :attr:`Report.skipped_only`.

    ``pass_rate`` is passed attempts over all attempts.  ``flakiness`` is zero
    unless the test is flaky, when it is the number of pass/fail transitions
    between consecutive attempts over the number of consecutive pairs.  The
    duration p95 uses the nearest-rank method over the ``time`` values of
    non-skipped ``<testcase>`` elements.

Deliberate limits
    One document per run; at most :data:`MAX_RUNS` runs; each document at most
    :data:`MAX_DOCUMENT_LENGTH` bytes (``bytes``) or characters (``str``).
    ``time`` is a non-negative decimal (optionally with an exponent or
    comma thousands separators) of at most :data:`MAX_TIME_CHARS` characters
    and at most :data:`MAX_DURATION_SECONDS` seconds.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

MAX_RUNS = 1000
MAX_DOCUMENT_LENGTH = 10 * 1024 * 1024
MAX_TIME_CHARS = 64
MAX_DURATION_SECONDS = 10**9

# Per-run history symbols: passed, failed, skipped, mixed, absent.
_HISTORY_SYMBOLS = frozenset("PFSM-")
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,3})?"
)
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|#~])")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element.

    ``attempts`` holds :data:`PASSED`/:data:`FAILED` in execution order and is
    empty for a skipped case.  ``duration`` is ``None`` when the case is
    skipped or has no ``time`` attribute.
    """

    classname: str
    name: str
    attempts: tuple[str, ...]
    duration: Decimal | None


@dataclass(frozen=True)
class TestSummary:
    """Aggregated results of one executed test.

    ``history`` has one symbol per run: ``P`` passed, ``F`` failed, ``S``
    skipped, ``M`` both passed and failed, ``-`` absent.  ``passed`` and
    ``failed`` count attempts; ``skipped`` counts skipped cases.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flakiness: Fraction
    duration_p95: Decimal | None
    history: str

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of attempts that passed."""
        return Fraction(self.passed, self.passed + self.failed)


@dataclass(frozen=True)
class Report:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked by flakiness then failure count (both descending),
    then class name and name.  ``skipped_only`` holds sorted
    ``(classname, name)`` pairs.
    """

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[tuple[str, str], ...]


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that aborts parsing as soon as a DOCTYPE starts."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_root(document: str | bytes) -> ET.Element:
    """Parse ``document`` into its root element, rejecting DOCTYPEs."""
    if not isinstance(document, (str, bytes)):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if len(document) > MAX_DOCUMENT_LENGTH:
        raise ValueError("JUnit XML document is too large")
    if isinstance(document, str):
        document = document.removeprefix("\ufeff")
    if not document.strip():
        raise ValueError("JUnit XML document is empty")
    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(document)
        return parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (LookupError, UnicodeError):
        raise ValueError("JUnit XML has an unsupported or invalid encoding") from None


def _parse_time(value: str) -> Decimal:
    """Convert a ``time`` attribute to an exact number of seconds."""
    text = value.strip()
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(text):
        raise ValueError("testcase time is not a valid non-negative decimal")
    seconds = Decimal(text.replace(",", ""))
    if seconds > MAX_DURATION_SECONDS:
        raise ValueError("testcase time is out of range")
    return seconds


def _parse_case(element: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = element.get("name")
    if name is None or not name.strip():
        raise ValueError("testcase is missing a non-empty name")
    tags = [_local_name(child.tag) for child in element]
    failed = "failure" in tags or "error" in tags
    skipped = (
        "skipped" in tags
        or element.get("status") in ("notrun", "disabled")
        or element.get("result") in ("skipped", "suppressed")
    )
    flaky_reruns = tags.count("flakyFailure") + tags.count("flakyError")
    failed_reruns = tags.count("rerunFailure") + tags.count("rerunError")
    if (flaky_reruns and (failed or skipped)) or (failed_reruns and not failed):
        raise ValueError("testcase has contradictory rerun elements")

    if failed:
        attempts = (FAILED,) * (1 + failed_reruns)
    elif skipped:
        attempts = ()
    else:
        attempts = (FAILED,) * flaky_reruns + (PASSED,)

    time = element.get("time")
    duration = None if time is None else _parse_time(time)
    return CaseResult(
        classname=element.get("classname", ""),
        name=name,
        attempts=attempts,
        duration=duration if attempts else None,
    )


def parse_junit_run(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its cases, in document order.

    A document with empty suites (or ``<testsuites/>``) yields ``()``.  An
    empty or blank document is an error.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        ValueError: if it is blank, too large, malformed, declares a DOCTYPE,
            has a root other than ``testsuites``/``testsuite``, has a
            ``<testcase>`` outside a ``<testsuite>``, or has a case with a
            missing name, invalid ``time`` or contradictory rerun elements.
    """
    root = _parse_root(document)
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    cases: list[CaseResult] = []
    stack: list[tuple[ET.Element, str]] = [(root, "")]
    while stack:
        element, parent = stack.pop()
        tag = _local_name(element.tag)
        if tag == "testcase":
            if parent != "testsuite":
                raise ValueError("<testcase> must be a child of <testsuite>")
            cases.append(_parse_case(element))
        stack.extend((child, tag) for child in reversed(element))
    return tuple(cases)


def _symbol(cases: list[CaseResult]) -> str:
    """Return the history symbol for one test's cases in one run."""
    if not cases:
        return "-"
    statuses = {status for case in cases for status in case.attempts}
    if not statuses:
        return "S"
    if len(statuses) > 1:
        return "M"
    return "P" if PASSED in statuses else "F"


def _summarize(
    classname: str, name: str, runs: list[list[CaseResult]]
) -> TestSummary:
    """Aggregate one executed test from its per-run cases."""
    cases = [case for run in runs for case in run]
    attempts = [status for case in cases for status in case.attempts]
    history = "".join(_symbol(run) for run in runs)
    passed = attempts.count(PASSED)
    failed = attempts.count(FAILED)
    flakiness = Fraction(0)

    if not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif "M" not in history and attempts == [PASSED] * passed + [FAILED] * failed:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
        changes = sum(a != b for a, b in zip(attempts, attempts[1:]))
        flakiness = Fraction(changes, len(attempts) - 1)

    durations = sorted(case.duration for case in cases if case.duration is not None)
    p95 = durations[(95 * len(durations) + 99) // 100 - 1] if durations else None
    return TestSummary(
        classname=classname,
        name=name,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=sum(not case.attempts for case in cases),
        flakiness=flakiness,
        duration_p95=p95,
        history=history,
    )


def _rank_key(test: TestSummary) -> tuple[Fraction, int, str, str]:
    """Sort key: flakiest first, then most failures, then identity."""
    return (-test.flakiness, -test.failed, test.classname, test.name)


def analyze_runs(runs: list[str | bytes] | tuple[str | bytes, ...]) -> Report:
    """Aggregate JUnit XML documents, ordered oldest run first.

    Runs whose suites are empty are accepted and appear as ``-`` in histories;
    an empty list of runs is an error.

    Raises:
        TypeError: if ``runs`` is not a list or tuple, or an item is not
            ``str`` or ``bytes``.
        ValueError: if there are no runs or more than :data:`MAX_RUNS`, or a
            document is invalid (see :func:`parse_junit_run`).
    """
    if not isinstance(runs, (list, tuple)):
        raise TypeError(f"runs must be a list or tuple, not {type(runs).__name__}")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must hold between 1 and {MAX_RUNS} documents")

    grouped: dict[tuple[str, str], list[list[CaseResult]]] = {}
    for index, document in enumerate(runs):
        for case in parse_junit_run(document):
            key = (case.classname, case.name)
            if key not in grouped:
                grouped[key] = [[] for _ in runs]
            grouped[key][index].append(case)

    tests: list[TestSummary] = []
    skipped_only: list[tuple[str, str]] = []
    for key, per_run in sorted(grouped.items()):
        if any(case.attempts for run in per_run for case in run):
            tests.append(_summarize(*key, per_run))
        else:
            skipped_only.append(key)
    return Report(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def _check_identity(classname: object, name: object) -> None:
    """Validate a test's class name and name."""
    for value in (classname, name):
        if not isinstance(value, str):
            raise TypeError("classname and name must be str")
        if _SURROGATE_RE.search(value):
            raise ValueError("classname and name must not contain surrogates")
    if not name.strip():
        raise ValueError("name must not be blank")


def _check_report(report: Report) -> None:
    """Validate a report before rendering it."""
    if not isinstance(report, Report):
        raise TypeError(f"report must be a Report, not {type(report).__name__}")
    if type(report.run_count) is not int:
        raise TypeError("run_count must be an int")
    if not 1 <= report.run_count <= MAX_RUNS:
        raise ValueError("run_count is out of range")
    if not isinstance(report.tests, tuple) or not isinstance(
        report.skipped_only, tuple
    ):
        raise TypeError("tests and skipped_only must be tuples")

    identities: list[tuple[str, str]] = []
    for test in report.tests:
        if not isinstance(test, TestSummary):
            raise TypeError("tests must hold TestSummary items")
        _check_identity(test.classname, test.name)
        counts = (test.passed, test.failed, test.skipped)
        if any(type(count) is not int for count in counts):
            raise TypeError("counts must be int")
        if min(counts) < 0 or test.passed + test.failed == 0:
            raise ValueError("counts are out of range")
        if test.classification not in CLASSIFICATIONS:
            raise ValueError("unknown classification")
        if not isinstance(test.flakiness, Fraction):
            raise TypeError("flakiness must be a Fraction")
        if not 0 <= test.flakiness <= 1:
            raise ValueError("flakiness is out of range")
        p95 = test.duration_p95
        if p95 is not None:
            if not isinstance(p95, Decimal):
                raise TypeError("duration_p95 must be a Decimal or None")
            if not p95.is_finite() or not 0 <= p95 <= MAX_DURATION_SECONDS:
                raise ValueError("duration_p95 is out of range")
        if not isinstance(test.history, str):
            raise TypeError("history must be a str")
        if len(test.history) != report.run_count or set(test.history) - (
            _HISTORY_SYMBOLS
        ):
            raise ValueError("history does not match the runs")
        identities.append((test.classname, test.name))

    for pair in report.skipped_only:
        if not isinstance(pair, tuple):
            raise TypeError("skipped_only must hold tuples")
        if len(pair) != 2:
            raise ValueError("skipped_only items must be (classname, name)")
        _check_identity(*pair)
        identities.append(pair)

    if len(set(identities)) != len(identities):
        raise ValueError("report lists a test more than once")


def _ratio(value: Fraction) -> str:
    """Format an exact fraction as ``numerator/denominator``."""
    return f"{value.numerator}/{value.denominator}"


def _seconds(value: Decimal | None) -> str | None:
    """Format a duration in plain notation without trailing zeros."""
    if value is None:
        return None
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def render_json(report: Report) -> str:
    """Render ``report`` as deterministic JSON with sorted keys.

    ``tests`` is in rank order; pass rates, flakiness and durations are exact
    strings.  A report with no tests is accepted.

    Raises:
        TypeError: if ``report`` or one of its fields has the wrong type.
        ValueError: if a field is empty, malformed or out of range.
    """
    _check_report(report)
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": test.classname,
                "name": test.name,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _ratio(test.pass_rate),
                "flakiness": _ratio(test.flakiness),
                "duration_p95": _seconds(test.duration_p95),
                "history": test.history,
            }
            for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1)
        ],
        "skipped_only": [
            {"classname": classname, "name": name}
            for classname, name in sorted(report.skipped_only)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(classname: str, name: str) -> str:
    """Return a test identifier that is safe inside a Markdown table."""
    text = f"{classname}.{name}" if classname else name
    text = _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "".join(
        char if char.isprintable() else f"\\\\u{ord(char):04x}" for char in text
    )


def render_markdown(report: Report) -> str:
    """Render ``report`` as a ranked Markdown triage table.

    Skipped-only tests follow in their own list.  A report with no tests
    yields a table with only its header.

    Raises:
        TypeError: if ``report`` or one of its fields has the wrong type.
        ValueError: if a field is empty, malformed or out of range.
    """
    _check_report(report)
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures "
        "| Skipped | p95 (s) | History |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(sorted(report.tests, key=_rank_key), 1):
        p95 = _seconds(test.duration_p95)
        lines.append(
            f"| {rank} | {_cell(test.classname, test.name)} "
            f"| {test.classification} | {_ratio(test.pass_rate)} "
            f"| {_ratio(test.flakiness)} | {test.failed} | {test.skipped} "
            f"| {'n/a' if p95 is None else p95} | `{test.history}` |"
        )
    if report.skipped_only:
        lines += ["", "## Skipped only", ""]
        lines += [f"- {_cell(*pair)}" for pair in sorted(report.skipped_only)]
    return "\n".join(lines) + "\n"

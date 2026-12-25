"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

:func:`classify_runs` takes JUnit XML documents, one per CI run, oldest first,
and :func:`render_json` / :func:`render_markdown` turn the result into triage
tables.

A test is identified by ``(classname, name)``; when ``classname`` is absent or
blank, the name of the enclosing ``<testsuite>`` is used in its place.  Each run
gives a test one outcome:

- ``failed``: a ``<failure>``, ``<error>``, ``<rerunFailure>`` or
  ``<rerunError>`` child;
- ``skipped``: a ``<skipped>`` child, or ``status="notrun"``/``"disabled"``;
- ``flaky``: passed only on retry (``<flakyFailure>``/``<flakyError>``), or
  listed several times in one run with both passing and failing results;
- ``passed``: any other case;
- ``missing``: the test is not listed in that run.

Classification ignores ``skipped`` and ``missing`` runs and reads a ``flaky``
run as a failure followed by a pass:

- ``stable_pass``: every result passed;
- ``stable_fail``: every result failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mixture, including a failure that was later fixed.

Tests that never executed get no classification and are listed separately.

The pass rate is the exact fraction of executed runs that passed cleanly.  The
failure count is the number of runs that were ``failed`` or ``flaky``.  The
flakiness score is, for ``flaky`` tests only, the fraction of adjacent results
that differ; it is zero otherwise.  The duration p95 is the nearest-rank 95th
percentile of the ``time`` values of all executed attempts, in seconds.

Deliberate limits: documents are ``str`` (decode files before calling), the
root must be ``<testsuites>`` or ``<testsuite>``, DOCTYPE and ENTITY
declarations are rejected, and sizes are bounded by :data:`MAX_RUNS`,
:data:`MAX_XML_CHARS`, :data:`MAX_TIME_CHARS` and
:data:`MAX_DURATION_SECONDS`.  Failure messages and captured output are never
copied into results or errors.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
FLAKY_RUN = "flaky"
MISSING = "missing"
OUTCOMES = (PASSED, FAILED, SKIPPED, FLAKY_RUN, MISSING)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

MAX_RUNS = 1000
MAX_XML_CHARS = 10_000_000
MAX_TIME_CHARS = 32
MAX_DURATION_SECONDS = Decimal(1_000_000_000)
MAX_DECIMAL_PLACES = 200

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error", "rerunFailure", "rerunError"})
_RETRY_TAGS = frozenset({"flakyFailure", "flakyError"})
_NOT_RUN_STATUSES = frozenset({"notrun", "disabled"})
_TIME_RE = re.compile(
    r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]{1,2})?"
)
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>|&~#])")


class JUnitError(ValueError):
    """A document is empty, too large, malformed or not a JUnit report."""


class UnsafeXMLError(JUnitError):
    """A document carries a DOCTYPE, ENTITY or other markup declaration."""


@dataclass(frozen=True)
class TestHistory:
    """The outcomes of one test across ordered runs.

    ``classname`` may be empty; ``name`` must not be blank.  ``outcomes`` holds
    one of :data:`OUTCOMES` per run.  ``durations`` holds the seconds of each
    timed, executed attempt and must be empty if the test never executed.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty or out of range as described above.
    """

    __test__ = False  # not a pytest test class

    classname: str
    name: str
    outcomes: tuple[str, ...]
    durations: tuple[Decimal, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.classname, str) or not isinstance(self.name, str):
            raise TypeError("classname and name must be str")
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if not isinstance(self.outcomes, tuple) or not all(
            isinstance(item, str) for item in self.outcomes
        ):
            raise TypeError("outcomes must be a tuple of str")
        if not 1 <= len(self.outcomes) <= MAX_RUNS:
            raise ValueError(f"outcomes must hold 1 to {MAX_RUNS} items")
        if any(item not in OUTCOMES for item in self.outcomes):
            raise ValueError("unknown outcome")
        if not isinstance(self.durations, tuple) or not all(
            isinstance(item, Decimal) for item in self.durations
        ):
            raise TypeError("durations must be a tuple of Decimal")
        if not all(_valid_duration(item) for item in self.durations):
            raise ValueError("duration out of range")
        if self.durations and not self._results():
            raise ValueError("a test that never executed cannot have durations")

    def _results(self) -> str:
        """Executed results as a string of ``P`` and ``F``."""
        codes = {PASSED: "P", FAILED: "F", FLAKY_RUN: "FP"}
        return "".join(codes.get(item, "") for item in self.outcomes)

    @property
    def classification(self) -> str | None:
        """The classification, or ``None`` if the test never executed."""
        results = self._results()
        if not results:
            return None
        if "F" not in results:
            return STABLE_PASS
        if "P" not in results:
            return STABLE_FAIL
        if "P" not in results[results.index("F") :]:
            return NEWLY_REGRESSED
        return FLAKY

    @property
    def executed_count(self) -> int:
        """Number of runs in which the test passed, failed or was flaky."""
        return sum(item in (PASSED, FAILED, FLAKY_RUN) for item in self.outcomes)

    @property
    def failure_count(self) -> int:
        """Number of runs in which a failure was observed."""
        return sum(item in (FAILED, FLAKY_RUN) for item in self.outcomes)

    @property
    def pass_rate(self) -> Fraction | None:
        """Clean passes over executed runs, or ``None`` if never executed."""
        executed = self.executed_count
        if not executed:
            return None
        return Fraction(self.outcomes.count(PASSED), executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of adjacent results that differ, for flaky tests only."""
        if self.classification != FLAKY:
            return Fraction(0)
        results = self._results()
        flips = sum(a != b for a, b in zip(results, results[1:]))
        return Fraction(flips, len(results) - 1)

    @property
    def duration_p95(self) -> Decimal | None:
        """Nearest-rank 95th percentile duration, or ``None`` if untimed."""
        if not self.durations:
            return None
        rank = (95 * len(self.durations) + 99) // 100
        return sorted(self.durations)[rank - 1]


@dataclass(frozen=True)
class FlakinessReport:
    """Histories of every test seen across ``run_count`` runs.

    ``histories`` may be empty, which is what runs of empty suites produce.

    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if ``run_count`` is out of range, a history does not have
            ``run_count`` outcomes, or two histories share an identity.
    """

    run_count: int
    histories: tuple[TestHistory, ...]

    def __post_init__(self) -> None:
        if type(self.run_count) is not int:
            raise TypeError("run_count must be an int")
        if not 1 <= self.run_count <= MAX_RUNS:
            raise ValueError(f"run_count must be 1 to {MAX_RUNS}")
        if not isinstance(self.histories, tuple) or not all(
            isinstance(item, TestHistory) for item in self.histories
        ):
            raise TypeError("histories must be a tuple of TestHistory")
        if any(len(item.outcomes) != self.run_count for item in self.histories):
            raise ValueError("every history needs one outcome per run")
        keys = {(item.classname, item.name) for item in self.histories}
        if len(keys) != len(self.histories):
            raise ValueError("duplicate test identity")

    @property
    def ranked(self) -> tuple[TestHistory, ...]:
        """Classified tests: most flaky, then most failures, then identity."""
        return tuple(
            sorted(
                (h for h in self.histories if h.classification is not None),
                key=lambda h: (-h.flakiness, -h.failure_count, h.classname, h.name),
            )
        )

    @property
    def unexecuted(self) -> tuple[TestHistory, ...]:
        """Tests with no classification, sorted by identity."""
        return tuple(
            sorted(
                (h for h in self.histories if h.classification is None),
                key=lambda h: (h.classname, h.name),
            )
        )


def _valid_duration(value: Decimal) -> bool:
    """Whether ``value`` is a finite duration within the supported range."""
    if not value.is_finite() or not 0 <= value <= MAX_DURATION_SECONDS:
        return False
    return value.as_tuple().exponent >= -MAX_DECIMAL_PLACES


def _reject_declarations(text: str) -> None:
    """Reject any ``<!...`` declaration in the prolog, in linear time.

    DOCTYPE, and therefore ENTITY, declarations are only legal there; anywhere
    else they make the document malformed, which the XML parser rejects.
    """
    position = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if text.startswith("<!--", position):
            start, end = position + 4, "-->"
        elif text.startswith("<?", position):
            start, end = position + 2, "?>"
        elif text.startswith("<!", position):
            raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
        else:
            return
        found = text.find(end, start)
        if found < 0:
            return  # unterminated: the XML parser reports it
        position = found + len(end)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_root(xml_text: str) -> ET.Element:
    """Validate ``xml_text`` and return its JUnit root element."""
    if not isinstance(xml_text, str):
        raise TypeError(f"xml_text must be str, not {type(xml_text).__name__}")
    if len(xml_text) > MAX_XML_CHARS:
        raise JUnitError(f"document exceeds {MAX_XML_CHARS} characters")
    # Strip every leading BOM before scanning: expat skips one of its own, so a
    # leftover BOM must never hide a declaration from the scan.
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise JUnitError("document is empty")
    _reject_declarations(text)
    if len(xml_text) - len(text) > 1:
        raise JUnitError("malformed XML: repeated byte order mark")
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeError):
        raise JUnitError("malformed XML") from None
    if _local_name(root.tag) not in ("testsuites", "testsuite"):
        raise JUnitError("root element must be <testsuites> or <testsuite>")
    return root


def _duration(raw: str) -> Decimal:
    """Parse a ``time`` attribute into exact seconds."""
    value = raw.strip()
    if len(value) > MAX_TIME_CHARS or not _TIME_RE.fullmatch(value):
        raise JUnitError("invalid testcase time")
    seconds = Decimal(value.replace(",", ""))
    if not _valid_duration(seconds):
        raise JUnitError("testcase time out of range")
    return seconds


def _outcome(testcase: ET.Element) -> str:
    """Classify one ``<testcase>`` element."""
    tags = {_local_name(child.tag) for child in testcase}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags or testcase.get("status") in _NOT_RUN_STATUSES:
        return SKIPPED
    if tags & _RETRY_TAGS:
        return FLAKY_RUN
    return PASSED


def _combine(outcomes: list[str]) -> str:
    """Merge the outcomes of one test listed several times in one run."""
    seen = set(outcomes)
    if FLAKY_RUN in seen or {PASSED, FAILED} <= seen:
        return FLAKY_RUN
    for outcome in (FAILED, PASSED):
        if outcome in seen:
            return outcome
    return SKIPPED


def parse_junit_run(xml_text: str) -> tuple[TestHistory, ...]:
    """Parse one JUnit XML document into single-run histories.

    Results are sorted by ``(classname, name)``.  A suite without test cases
    yields an empty tuple; an empty document is an error.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document has a DOCTYPE or ENTITY declaration.
        JUnitError: if the document is empty, too large, malformed, not a
            JUnit report, or has a test case that is misplaced, unnamed or has
            an invalid ``time``.
    """
    root = _parse_root(xml_text)
    found: dict[tuple[str, str], tuple[list[str], list[Decimal]]] = {}
    pending = [root]
    while pending:
        parent = pending.pop()
        is_suite = _local_name(parent.tag) == "testsuite"
        for child in parent:
            tag = _local_name(child.tag)
            if tag == "testsuite":
                pending.append(child)
            elif tag == "testcase":
                if not is_suite:
                    raise JUnitError("<testcase> must be inside a <testsuite>")
                name = child.get("name", "")
                if not name.strip():
                    raise JUnitError("testcase without a name")
                classname = child.get("classname", "")
                if not classname.strip():
                    classname = parent.get("name", "")
                outcomes, durations = found.setdefault((classname, name), ([], []))
                outcome = _outcome(child)
                outcomes.append(outcome)
                raw = child.get("time")
                if raw is not None:
                    seconds = _duration(raw)
                    if outcome != SKIPPED:
                        durations.append(seconds)
    return tuple(
        TestHistory(
            classname,
            name,
            (_combine(outcomes),),
            tuple(sorted(durations)),
        )
        for (classname, name), (outcomes, durations) in sorted(found.items())
    )


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents of ordered CI runs, oldest first.

    ``runs`` needs at least one document; documents with empty suites are
    accepted and contribute ``missing`` outcomes.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings (a lone string is
            rejected).
        ValueError: if there are no runs or more than :data:`MAX_RUNS`.
        UnsafeXMLError: if a document has a DOCTYPE or ENTITY declaration.
        JUnitError: if a document is invalid; see :func:`parse_junit_run`.
    """
    if isinstance(runs, (str, bytes, bytearray)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of str")
    if not 1 <= len(runs) <= MAX_RUNS:
        raise ValueError(f"runs must hold 1 to {MAX_RUNS} documents")
    if not all(isinstance(run, str) for run in runs):
        raise TypeError("every run must be a str")

    outcomes: dict[tuple[str, str], list[str]] = {}
    durations: dict[tuple[str, str], list[Decimal]] = {}
    for index, run in enumerate(runs):
        for history in parse_junit_run(run):
            key = (history.classname, history.name)
            outcomes.setdefault(key, [MISSING] * len(runs))[index] = history.outcomes[0]
            durations.setdefault(key, []).extend(history.durations)
    return FlakinessReport(
        len(runs),
        tuple(
            TestHistory(*key, tuple(outcomes[key]), tuple(durations[key]))
            for key in sorted(outcomes)
        ),
    )


def _seconds_text(value: Decimal | None) -> str | None:
    """Format exact seconds without exponent or trailing zeros."""
    if value is None:
        return None
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _fraction_text(value: Fraction) -> str:
    """Format a fraction as ``numerator/denominator``, even when whole."""
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as JSON with sorted keys and ranked tests.

    Pass rate and flakiness are exact ``"n/d"`` strings, p95 is an exact
    decimal string of seconds or ``null``.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "classname": h.classname,
                "name": h.name,
                "classification": h.classification,
                "flakiness": _fraction_text(h.flakiness),
                "failure_count": h.failure_count,
                "executed_count": h.executed_count,
                "pass_rate": _fraction_text(h.pass_rate),
                "duration_p95": _seconds_text(h.duration_p95),
                "outcomes": list(h.outcomes),
            }
            for rank, h in enumerate(report.ranked, start=1)
        ],
        "unexecuted": [
            {"classname": h.classname, "name": h.name, "outcomes": list(h.outcomes)}
            for h in report.unexecuted
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    """Make arbitrary text safe for one Markdown table cell."""
    printable = "".join(
        char if char.isprintable() else f"U+{ord(char):04X}" for char in text
    )
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", printable)


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a ranked Markdown triage table.

    A second table lists unexecuted tests when there are any.  A report without
    classified tests yields the table header only.

    Raises:
        TypeError: if ``report`` is not a :class:`FlakinessReport`.
    """
    if not isinstance(report, FlakinessReport):
        raise TypeError("report must be a FlakinessReport")
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Class | Test | Classification | Flakiness | Failures "
        "| Pass rate | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, h in enumerate(report.ranked, start=1):
        p95 = _seconds_text(h.duration_p95)
        lines.append(
            f"| {rank} | {_cell(h.classname)} | {_cell(h.name)} "
            f"| {h.classification} | {_fraction_text(h.flakiness)} "
            f"| {h.failure_count} | {_fraction_text(h.pass_rate)} "
            f"| {'-' if p95 is None else p95} |"
        )
    if report.unexecuted:
        lines += ["", "## Never executed", "", "| Class | Test |", "| --- | --- |"]
        lines += [
            f"| {_cell(h.classname)} | {_cell(h.name)} |" for h in report.unexecuted
        ]
    return "\n".join(lines) + "\n"

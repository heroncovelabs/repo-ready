"""Normalize JUnit XML and TAP test reports into one deterministic summary.

Both parsers return a :class:`TestRunSummary` with passed/failed/skipped
counts, the per-case outcomes in report order, and the sorted, de-duplicated
identifiers of failing tests.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Failure messages, captured
output and other free text from the reports are intentionally dropped so
secrets printed by tests do not propagate into the summary or error messages.

TAP parsing is lenient: unrecognised lines (comments, YAML diagnostics,
indented subtests, plans) are ignored and parsing stops at ``Bail out!``.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})

# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_TAP_TEST_RE = re.compile(
    r"^(?P<status>not ok|ok)\b\s*(?P<number>\d+)?\s*(?P<rest>.*)$"
)
_TAP_DIRECTIVE_RE = re.compile(r"(?<!\\)#\s*(?P<directive>.*)$")
_TAP_BAIL_OUT_RE = re.compile(r"^Bail out!", re.IGNORECASE)


@dataclass(frozen=True)
class TestCaseOutcome:
    """The normalized outcome of a single test case.

    ``identifier`` is ``classname.name`` for JUnit (or just ``name`` when no
    class is given) and the test description for TAP.  ``status`` is one of
    :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str


@dataclass(frozen=True)
class TestRunSummary:
    """Aggregate counts and outcomes for one test report."""

    __test__ = False  # not a pytest test class

    passed: int
    failed: int
    skipped: int
    failing_tests: tuple[str, ...]
    cases: tuple[TestCaseOutcome, ...]

    @property
    def total(self) -> int:
        """Total number of test cases seen in the report."""
        return self.passed + self.failed + self.skipped


def _summarize(cases: Iterable[TestCaseOutcome]) -> TestRunSummary:
    """Build a :class:`TestRunSummary` from outcomes in report order."""
    ordered = tuple(cases)
    statuses = [case.status for case in ordered]
    return TestRunSummary(
        passed=statuses.count(PASSED),
        failed=statuses.count(FAILED),
        skipped=statuses.count(SKIPPED),
        failing_tests=tuple(
            sorted({case.identifier for case in ordered if case.status == FAILED})
        ),
        cases=ordered,
    )


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _junit_outcome(testcase: ET.Element) -> TestCaseOutcome:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return TestCaseOutcome(identifier=identifier, status=status)


def parse_junit_xml(xml_text: str) -> TestRunSummary:
    """Parse a JUnit XML report into a :class:`TestRunSummary`.

    Every ``<testcase>`` element in the document is counted, whatever its
    nesting under ``<testsuites>``/``<testsuite>``; XML namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child is failed, one
    with a ``<skipped>`` child is skipped, and any other case passed.

    Empty or whitespace-only input yields an empty summary.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or is not well-formed
            XML.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return _summarize(())
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return _summarize(
        _junit_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _tap_outcome(line: str, ordinal: int) -> TestCaseOutcome | None:
    """Classify one TAP line, or return ``None`` if it is not a test line."""
    match = _TAP_TEST_RE.match(line)
    if match is None:
        return None

    rest = match.group("rest")
    directive = ""
    directive_match = _TAP_DIRECTIVE_RE.search(rest)
    if directive_match is not None:
        directive = directive_match.group("directive").strip().lower()
        rest = rest[: directive_match.start()]

    description = rest.strip()
    if description.startswith("-"):
        description = description[1:].strip()
    description = description.replace("\\#", "#")
    identifier = description or match.group("number") or str(ordinal)

    if directive.startswith(("skip", "todo")):
        status = SKIPPED
    elif match.group("status") == "ok":
        status = PASSED
    else:
        status = FAILED
    return TestCaseOutcome(identifier=identifier, status=status)


def parse_tap(tap_text: str) -> TestRunSummary:
    """Parse a TAP (Test Anything Protocol) stream into a :class:`TestRunSummary`.

    Only unindented ``ok``/``not ok`` lines are counted; indented subtests and
    YAML diagnostics are left to their parent test line.  A ``# SKIP`` or
    ``# TODO`` directive marks the test skipped regardless of its result, so
    expected failures are not reported as failing.  The identifier is the
    test description, falling back to the test number (or its position in the
    stream when unnumbered).  Parsing stops at a ``Bail out!`` line.

    Empty or whitespace-only input yields an empty summary.

    Raises:
        TypeError: if ``tap_text`` is not a string.
    """
    if not isinstance(tap_text, str):
        raise TypeError("tap_text must be a str")

    cases: list[TestCaseOutcome] = []
    for raw_line in tap_text.splitlines():
        line = raw_line.rstrip()
        if _TAP_BAIL_OUT_RE.match(line):
            break
        outcome = _tap_outcome(line, len(cases) + 1)
        if outcome is not None:
            cases.append(outcome)
    return _summarize(cases)

"""Parse pytest JUnit XML reports into pass, fail, error and skip counts.

``pytest --junitxml`` writes one ``<testcase>`` per test, with a
``<failure>`` child for assertion failures, an ``<error>`` child for
setup/teardown or collection errors and a ``<skipped>`` child for skips and
expected failures.  :func:`parse_pytest_junit_xml` turns such a report, from a
public repo or a private repo CI run alike, into a deterministic
:class:`PytestJUnitReport` suitable for Graded acceptance evidence.

XXE and entity-expansion attacks are rejected: every document is first
scanned with :mod:`xml.parsers.expat` and refused as soon as a DOCTYPE or any
entity declaration is seen, before the element tree is built.  Failure
messages and captured output are dropped, so secrets printed by tests never
reach the report or error messages.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import NoReturn
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
ERROR = "error"
SKIPPED = "skipped"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or entities (possible XXE)."""


@dataclass(frozen=True)
class PytestCaseResult:
    """The outcome of one ``<testcase>``.

    ``identifier`` is ``classname::name`` (or just ``name`` when no class is
    given) and ``outcome`` is one of :data:`PASSED`, :data:`FAILED`,
    :data:`ERROR` or :data:`SKIPPED`.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    outcome: str


@dataclass(frozen=True)
class PytestJUnitReport:
    """Aggregate counts and per-case outcomes for one pytest JUnit report."""

    __test__ = False  # not a pytest test class

    passed: int
    failed: int
    errors: int
    skipped: int
    cases: tuple[PytestCaseResult, ...]

    @property
    def total(self) -> int:
        """Number of test cases in the report."""
        return self.passed + self.failed + self.errors + self.skipped

    @property
    def ok(self) -> bool:
        """``True`` when no case failed or errored."""
        return self.failed == 0 and self.errors == 0

    def identifiers(self, outcome: str) -> tuple[str, ...]:
        """Sorted, de-duplicated identifiers of cases with ``outcome``."""
        if outcome not in (PASSED, FAILED, ERROR, SKIPPED):
            raise ValueError(f"unknown outcome: {outcome!r}")
        return tuple(sorted({c.identifier for c in self.cases if c.outcome == outcome}))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary with deterministic ordering."""
        return {
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "skipped": self.skipped,
            "total": self.total,
            "ok": self.ok,
            "failed_tests": list(self.identifiers(FAILED)),
            "error_tests": list(self.identifiers(ERROR)),
        }


def _reject_dtd(*_args: object) -> NoReturn:
    raise UnsafeXMLError("JUnit XML with a DOCTYPE or entity declaration is rejected")


def _check_safe(data: str | bytes) -> None:
    """Fail on DTDs or entity declarations, and on malformed XML."""
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    parser.UnparsedEntityDeclHandler = _reject_dtd
    parser.ExternalEntityRefHandler = _reject_dtd
    try:
        parser.Parse(data, True)
    except expat.ExpatError as exc:
        raise ValueError(
            f"malformed JUnit XML at line {exc.lineno}, column {exc.offset}"
        ) from None


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_result(testcase: ET.Element) -> PytestCaseResult:
    """Classify one ``<testcase>``; error beats failure beats skip."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = "::".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if "error" in child_tags:
        outcome = ERROR
    elif "failure" in child_tags:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return PytestCaseResult(identifier=identifier, outcome=outcome)


def parse_pytest_junit_xml(data: str | bytes) -> PytestJUnitReport:
    """Parse a pytest JUnit XML report into a :class:`PytestJUnitReport`.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is counted in document order and XML namespaces are
    ignored.  A case with an ``<error>`` child counts as an error (pytest adds
    one for teardown errors even after a failure), else ``<failure>`` makes it
    failed, else ``<skipped>`` makes it skipped (including ``xfail``), else it
    passed.  Suite-level ``tests``/``failures`` attributes are not trusted.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        UnsafeXMLError: if the document declares a DOCTYPE or entities.
        ValueError: if the input is empty, malformed, or has another root
            element.  Messages never include document content.
    """
    if not isinstance(data, (str, bytes)):
        raise TypeError("JUnit XML must be str or bytes")
    if not data.strip():
        raise ValueError("JUnit XML is empty")
    _check_safe(data)
    root = ET.fromstring(data)
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    cases = tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )
    outcomes = [case.outcome for case in cases]
    return PytestJUnitReport(
        passed=outcomes.count(PASSED),
        failed=outcomes.count(FAILED),
        errors=outcomes.count(ERROR),
        skipped=outcomes.count(SKIPPED),
        cases=cases,
    )

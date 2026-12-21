"""Aggregate Graded acceptance evidence into one binary accept/reject decision.

A Graded delivery is judged on two kinds of evidence:

* :class:`CheckResult` - the outcome of one deterministic check, such as an
  acceptance or regression command.
* :class:`CriterionVerdict` - the reviewer's ``"pass"``/``"fail"`` verdict on
  one contract criterion.  Criteria are ``must`` by default; a failing
  non-``must`` criterion is reported as advisory and never rejects.

:func:`aggregate_acceptance` fails closed: the decision is ``"accept"`` only
when there is at least one check, every check passed, every ``must``
criterion passed and every expected criterion has a verdict.  Otherwise it is
``"reject"`` with sorted, human-readable reasons.  The result depends only on
the evidence, never on its input order, and applies equally to a public repo
or a private repo delivery.  Malformed evidence raises
:class:`AcceptanceGateError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar

_T = TypeVar("_T")

ACCEPT = "accept"
REJECT = "reject"
VERDICTS = ("fail", "pass")
REPO_VISIBILITIES = ("private repo", "public repo")
SIGNATURE = "The Ormas team"


class AcceptanceGateError(ValueError):
    """Raised for malformed check results, verdicts or gate arguments."""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one deterministic check."""

    check_id: str
    passed: bool
    detail: str = ""

    def __post_init__(self) -> None:
        _require_id(self.check_id, "check_id")
        if not isinstance(self.passed, bool):
            raise AcceptanceGateError(f"check {self.check_id!r}: passed must be a bool")
        if not isinstance(self.detail, str):
            raise AcceptanceGateError(f"check {self.check_id!r}: detail must be a string")


@dataclass(frozen=True)
class CriterionVerdict:
    """Graded verdict on one contract criterion."""

    criterion_id: str
    verdict: str
    must: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        _require_id(self.criterion_id, "criterion_id")
        if self.verdict not in VERDICTS:
            raise AcceptanceGateError(
                f"criterion {self.criterion_id!r}: verdict must be one of {VERDICTS}"
            )
        if not isinstance(self.must, bool):
            raise AcceptanceGateError(f"criterion {self.criterion_id!r}: must must be a bool")
        if not isinstance(self.note, str):
            raise AcceptanceGateError(f"criterion {self.criterion_id!r}: note must be a string")

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"


@dataclass(frozen=True)
class GateDecision:
    """Binary decision together with the evidence that produced it.

    All id tuples are sorted.  ``reasons`` is empty exactly when ``accepted``.
    """

    accepted: bool
    repo_visibility: str
    failed_checks: tuple[str, ...]
    failed_criteria: tuple[str, ...]
    missing_criteria: tuple[str, ...]
    advisory_failures: tuple[str, ...]
    reasons: tuple[str, ...]
    check_count: int
    criterion_count: int

    @property
    def decision(self) -> str:
        return ACCEPT if self.accepted else REJECT

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "advisory_failures": list(self.advisory_failures),
            "check_count": self.check_count,
            "criterion_count": self.criterion_count,
            "decision": self.decision,
            "failed_checks": list(self.failed_checks),
            "failed_criteria": list(self.failed_criteria),
            "missing_criteria": list(self.missing_criteria),
            "reasons": list(self.reasons),
            "repo_visibility": self.repo_visibility,
        }

    def render_markdown(self) -> str:
        """Return a short Markdown summary signed by :data:`SIGNATURE`."""
        lines = [
            f"## Graded acceptance gate: {self.decision.upper()}",
            "",
            f"- Scope: {self.repo_visibility}",
            f"- Deterministic checks: {self.check_count}",
            f"- Criterion verdicts: {self.criterion_count}",
        ]
        if self.reasons:
            lines += ["", "### Reasons", ""]
            lines += [f"- {reason}" for reason in self.reasons]
        if self.advisory_failures:
            lines += ["", "### Advisory", ""]
            lines += [
                f"- non-must criterion failed: {criterion_id}"
                for criterion_id in self.advisory_failures
            ]
        lines += ["", f"-- {SIGNATURE}", ""]
        return "\n".join(lines)


def aggregate_acceptance(
    checks: Iterable[CheckResult],
    verdicts: Iterable[CriterionVerdict],
    *,
    expected_criteria: Iterable[str] = (),
    repo_visibility: str = "private repo",
) -> GateDecision:
    """Combine check results and criterion verdicts into a :class:`GateDecision`.

    ``expected_criteria`` lists criterion ids that must each have a verdict;
    a missing one rejects the delivery.  Raises :class:`AcceptanceGateError`
    for items of the wrong type, duplicate ids, invalid expected ids or an
    unknown ``repo_visibility``.
    """
    if repo_visibility not in REPO_VISIBILITIES:
        raise AcceptanceGateError(
            f"repo_visibility must be one of {REPO_VISIBILITIES}, got {repo_visibility!r}"
        )
    checks_by_id = _index(checks, CheckResult, "check_id", "check")
    verdicts_by_id = _index(verdicts, CriterionVerdict, "criterion_id", "criterion")
    if isinstance(expected_criteria, str):
        raise AcceptanceGateError("expected_criteria must be an iterable of ids, not a string")
    expected: set[str] = set()
    for criterion_id in expected_criteria:
        _require_id(criterion_id, "expected criterion id")
        expected.add(criterion_id)

    failed_checks = tuple(sorted(cid for cid, c in checks_by_id.items() if not c.passed))
    failed_criteria = tuple(
        sorted(cid for cid, v in verdicts_by_id.items() if v.must and not v.passed)
    )
    advisory_failures = tuple(
        sorted(cid for cid, v in verdicts_by_id.items() if not v.must and not v.passed)
    )
    missing_criteria = tuple(sorted(expected - verdicts_by_id.keys()))

    reasons: list[str] = []
    if not checks_by_id:
        reasons.append("no deterministic check results were provided")
    reasons += [f"check failed: {cid}" for cid in failed_checks]
    reasons += [f"must criterion failed: {cid}" for cid in failed_criteria]
    reasons += [f"criterion has no verdict: {cid}" for cid in missing_criteria]

    return GateDecision(
        accepted=not reasons,
        repo_visibility=repo_visibility,
        failed_checks=failed_checks,
        failed_criteria=failed_criteria,
        missing_criteria=missing_criteria,
        advisory_failures=advisory_failures,
        reasons=tuple(reasons),
        check_count=len(checks_by_id),
        criterion_count=len(verdicts_by_id),
    )


def _index(items: Iterable[object], kind: type[_T], id_field: str, label: str) -> dict[str, _T]:
    error = AcceptanceGateError(f"expected an iterable of {kind.__name__}")
    if isinstance(items, (str, bytes)):
        raise error
    try:
        iterator = iter(items)
    except TypeError:
        raise error from None
    indexed: dict[str, _T] = {}
    for item in iterator:
        if not isinstance(item, kind):
            raise AcceptanceGateError(f"expected {kind.__name__}, got {type(item).__name__}")
        item_id = getattr(item, id_field)
        if item_id in indexed:
            raise AcceptanceGateError(f"duplicate {label} id: {item_id!r}")
        indexed[item_id] = item
    return indexed


def _require_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceGateError(f"{name} must be a non-empty string")

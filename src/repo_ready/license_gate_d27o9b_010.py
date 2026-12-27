"""Parse SPDX 2.x license expressions and gate a dependency inventory.

This module checks expression syntax, not membership in a particular release
of the SPDX License List. License terms not explicitly allowed by the policy
cannot pass. The module performs no network or filesystem lookups.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

class SPDXExpressionError(ValueError):
    """An SPDX expression is malformed or exceeds the parser's nesting limit."""

@dataclass(frozen=True)
class LicenseTerm:
    identifier: str
    or_later: bool = False
    exception: str | None = None

    @property
    def license_id(self) -> str:
        return self.identifier + ("+" if self.or_later else "")

    @property
    def label(self) -> str:
        if self.exception is not None:
            return f"{self.license_id} WITH {self.exception}"
        return self.license_id

@dataclass(frozen=True)
class And:
    operands: tuple[Expression, ...]

@dataclass(frozen=True)
class Or:
    operands: tuple[Expression, ...]

Expression = LicenseTerm | And | Or

_ID = r"[A-Za-z0-9.-]+"
_TOKEN = re.compile(rf"[ \t\r\n]+|{_ID}(?::{_ID})?|.", re.DOTALL)
_IDENTIFIER = re.compile(_ID)
_LICENSE_REF = re.compile(
    rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}", re.IGNORECASE | re.ASCII
)
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})
_WHITESPACE = " \t\r\n"
_MAX_NESTING = 100

def _is_reference_like(text: str) -> bool:
    return text.casefold().startswith(("licenseref-", "documentref-"))

def _is_plain_id(text: str) -> bool:
    return (
        _IDENTIFIER.fullmatch(text) is not None
        and text.casefold() not in _RESERVED
        and not _is_reference_like(text)
    )

class _Parser:
    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens = (
            match for match in _TOKEN.finditer(source)
            if match.group()[0] not in _WHITESPACE
        )
        self.current = next(self.tokens, None)

    @property
    def token(self) -> str:
        return "" if self.current is None else self.current.group()

    @property
    def position(self) -> int:
        return len(self.source) if self.current is None else self.current.start()

    def _error(self, message: str) -> SPDXExpressionError:
        return SPDXExpressionError(f"{message} at column {self.position + 1}")

    def _advance(self) -> None:
        self.current = next(self.tokens, None)

    def _take_operator(self, operator: str) -> bool:
        if self.token != operator:
            return False
        start = self.position
        end = start + len(operator)
        if (
            start == 0
            or end == len(self.source)
            or self.source[start - 1] not in _WHITESPACE
            or self.source[end] not in _WHITESPACE
        ):
            raise self._error(f"{operator} must have whitespace on both sides")
        self._advance()
        return True

    def parse(self) -> Expression:
        expression = self._or(0)
        if self.current is not None:
            raise self._error(f"Unexpected token {self.token!r}")
        return expression

    def _or(self, depth: int) -> Expression:
        first = self._and(depth)
        if not self._take_operator("OR"):
            return first
        operands = [first, self._and(depth)]
        while self._take_operator("OR"):
            operands.append(self._and(depth))
        return Or(tuple(operands))

    def _and(self, depth: int) -> Expression:
        first = self._primary(depth)
        if not self._take_operator("AND"):
            return first
        operands = [first, self._primary(depth)]
        while self._take_operator("AND"):
            operands.append(self._primary(depth))
        return And(tuple(operands))

    def _primary(self, depth: int) -> Expression:
        if self.token == "(":
            if depth >= _MAX_NESTING:
                raise self._error("Parentheses nested too deeply")
            self._advance()
            expression = self._or(depth + 1)
            if self.token != ")":
                raise self._error("Expected ')'")
            self._advance()
            return expression

        identifier = self.token
        is_reference = _LICENSE_REF.fullmatch(identifier) is not None
        if not is_reference and not _is_plain_id(identifier):
            raise self._error("Expected a license identifier or '('")
        identifier_end = self.position + len(identifier)
        self._advance()

        or_later = self.token == "+"
        if or_later:
            if is_reference or self.position != identifier_end:
                raise self._error("'+' must directly follow a non-reference license identifier")
            self._advance()

        exception = None
        if self._take_operator("WITH"):
            if not _is_plain_id(self.token):
                raise self._error("Expected a license exception identifier")
            exception = self.token
            self._advance()
        return LicenseTerm(identifier, or_later, exception)

def parse_spdx_expression(source: str) -> Expression:
    """Parse an expression with precedence WITH, then AND, then OR.

    Operators are uppercase. WITH attaches to a single license term, not a
    parenthesized expression. LicenseRef and qualified DocumentRef references
    are supported. NONE and NOASSERTION are not license expressions.
    """
    if not isinstance(source, str):
        raise SPDXExpressionError("Expected an SPDX expression string")
    return _Parser(source).parse()

def _policy_terms(values: Iterable[str], field: str) -> frozenset[str]:
    if isinstance(values, str):
        raise TypeError(f"{field} must be a collection of license terms, not a string")
    terms = set()
    for value in values:
        expression = parse_spdx_expression(value)
        if not isinstance(expression, LicenseTerm):
            raise ValueError(f"{field} requires individual license terms: {value!r}")
        terms.add(expression.label.casefold())
    return frozenset(terms)

@dataclass(frozen=True, init=False)
class LicensePolicy:
    """Case-insensitive sets of individual SPDX terms, including WITH pairs.

    Deny takes precedence over review and allow. Review takes precedence over
    allow. Deny and review entries for a bare identifier also apply to that
    identifier with a '+' suffix or a WITH exception; a deny or review entry
    for a '+' term also applies if that term carries an exception. Allow
    entries require an exact term match: approving a bare license or an
    exception alone does not approve the combination.
    """

    allowlist: frozenset[str]
    denylist: frozenset[str]
    copyleft_review: frozenset[str]

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowlist", _policy_terms(allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _policy_terms(denylist, "denylist"))
        object.__setattr__(
            self, "copyleft_review", _policy_terms(copyleft_review, "copyleft_review")
        )

class DecisionStatus(StrEnum):
    ALLOWED = "allowed"
    REVIEW = "review"
    DENIED = "denied"

_SEVERITY = {DecisionStatus.ALLOWED: 0, DecisionStatus.REVIEW: 1, DecisionStatus.DENIED: 2}

@dataclass(frozen=True)
class LicenseDecision:
    status: DecisionStatus
    reason: str

    @property
    def passed(self) -> bool:
        return self.status == DecisionStatus.ALLOWED

def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> LicenseDecision:
    label = term.label
    applicable = (label.casefold(), term.license_id.casefold(), term.identifier.casefold())
    for key in applicable:
        if key in policy.denylist:
            return LicenseDecision(DecisionStatus.DENIED, f"{label}: matches the denylist")
    for key in applicable:
        if key in policy.copyleft_review:
            return LicenseDecision(DecisionStatus.REVIEW, f"{label}: requires copyleft review")
    if label.casefold() in policy.allowlist:
        return LicenseDecision(DecisionStatus.ALLOWED, f"{label}: explicitly allowed")
    return LicenseDecision(DecisionStatus.DENIED, f"{label}: not on the allowlist")

def _evaluate(expression: Expression, policy: LicensePolicy) -> LicenseDecision:
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)

    # AND requires all operands; OR permits the least restrictive alternative.
    # For ties, report the first decisive operand in source order.
    is_and = isinstance(expression, And)
    decisions = [_evaluate(operand, policy) for operand in expression.operands]
    decisive = (max if is_and else min)(
        decisions, key=lambda decision: _SEVERITY[decision.status]
    )
    if is_and:
        summary = (
            "All AND terms allowed" if decisive.passed
            else "AND requires every term to pass"
        )
    elif decisive.passed:
        summary = "An OR alternative is allowed"
    else:
        summary = "No OR alternative passes"
    return LicenseDecision(decisive.status, f"{summary}; {decisive.reason}")

def evaluate_expression(source: str, policy: LicensePolicy) -> LicenseDecision:
    """Parse the entire expression before applying policy, even across OR branches."""
    return _evaluate(parse_spdx_expression(source), policy)

@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str

@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: LicenseDecision

    @property
    def status(self) -> DecisionStatus:
        return self.decision.status

    @property
    def reason(self) -> str:
        return self.decision.reason

    @property
    def passed(self) -> bool:
        return self.decision.passed

@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.decisions)

def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateResult:
    """Evaluate all components in input order; review and denial both block the gate.

    An empty inventory passes. A malformed expression aborts the gate with
    SPDXExpressionError and identifies the affected component.
    """
    decisions = []
    for component in components:
        try:
            decision = evaluate_expression(component.license_expression, policy)
        except SPDXExpressionError as error:
            raise SPDXExpressionError(f"Component {component.name!r}: {error}") from error
        decisions.append(ComponentDecision(component, decision))
    return GateResult(tuple(decisions))

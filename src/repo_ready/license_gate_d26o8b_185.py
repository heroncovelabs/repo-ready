"""Evaluate declared dependency licenses against a local repository policy.

This module validates expression syntax, not membership in the SPDX License
List. License and exception identifiers are compared case-insensitively.
Approval requires a policy match for the complete license term, including any
exception or trailing '+'. Denials and review requirements on a base term
also apply when that term carries an exception.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

class SPDXExpressionError(ValueError):
    """An invalid or unsupported SPDX expression."""

    def __init__(self, message: str, position: int) -> None:
        self.position = position
        super().__init__(f"{message} at column {position + 1}")

@dataclass(frozen=True)
class LicenseTerm:
    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"

@dataclass(frozen=True)
class AllOf:
    operands: tuple[Expression, ...]

@dataclass(frozen=True)
class AnyOf:
    operands: tuple[Expression, ...]

Expression = LicenseTerm | AllOf | AnyOf

_ID = r"[A-Za-z0-9.-]+"
_LISTED_ID = re.compile(_ID)
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}")
_TOKEN = re.compile(r"\s+|[A-Za-z0-9.:-]+|[()+]")
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_RESERVED = _OPERATORS | {"NONE", "NOASSERTION"}
_MAX_NESTING = 64

@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int

def _tokenize(text: str) -> Iterable[_Token]:
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise SPDXExpressionError(f"Unexpected character {text[position]!r}", position)
        value = match.group()
        if not value.isspace():
            if value in _OPERATORS and (
                (position > 0 and not text[position - 1].isspace())
                or (match.end() < len(text) and not text[match.end()].isspace())
            ):
                raise SPDXExpressionError(f"Expected whitespace around {value}", position)
            yield _Token(value, position, match.end())
        position = match.end()
    yield _Token("", position, position)

class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = iter(_tokenize(text))
        self.current = next(self.tokens)

    def _advance(self) -> _Token:
        token = self.current
        self.current = next(self.tokens)
        return token

    def _accept(self, value: str) -> bool:
        if self.current.text != value:
            return False
        self._advance()
        return True

    def parse(self) -> Expression:
        result = self._parse_or(0)
        if self.current.text:
            raise SPDXExpressionError(
                f"Unexpected token {self.current.text!r}; expected AND, OR, or end of expression",
                self.current.start,
            )
        return result

    def _parse_or(self, depth: int) -> Expression:
        operands = [self._parse_and(depth)]
        while self._accept("OR"):
            operands.append(self._parse_and(depth))
        return operands[0] if len(operands) == 1 else AnyOf(tuple(operands))

    def _parse_and(self, depth: int) -> Expression:
        operands = [self._parse_primary(depth)]
        while self._accept("AND"):
            operands.append(self._parse_primary(depth))
        return operands[0] if len(operands) == 1 else AllOf(tuple(operands))

    def _parse_primary(self, depth: int) -> Expression:
        token = self.current
        if token.text == "(":
            if depth >= _MAX_NESTING:
                raise SPDXExpressionError("Parenthesis nesting limit exceeded", token.start)
            self._advance()
            expression = self._parse_or(depth + 1)
            if not self._accept(")"):
                raise SPDXExpressionError("Expected ')'", self.current.start)
            return expression

        identifier = token.text
        is_reference = _LICENSE_REF.fullmatch(identifier) is not None
        is_listed_id = (
            _LISTED_ID.fullmatch(identifier) is not None
            and identifier.upper() not in _RESERVED
            and not identifier.startswith(("LicenseRef-", "DocumentRef-"))
        )
        if not (is_reference or is_listed_id):
            raise SPDXExpressionError("Expected a license identifier or '('", token.start)
        self._advance()

        if self.current.text == "+":
            if not is_listed_id or self.current.start != token.end:
                raise SPDXExpressionError(
                    "'+' must immediately follow a non-reference license identifier",
                    self.current.start,
                )
            self._advance()
            identifier += "+"

        exception = None
        if self._accept("WITH"):
            token = self.current
            if (
                not _LISTED_ID.fullmatch(token.text)
                or token.text.upper() in _RESERVED
                or token.text.startswith(("LicenseRef-", "DocumentRef-"))
            ):
                raise SPDXExpressionError("Expected an exception identifier after WITH", token.start)
            exception = self._advance().text
        return LicenseTerm(identifier, exception)

def parse_spdx_expression(expression: str) -> Expression:
    """Parse an expression with precedence WITH, then AND, then OR."""
    if not isinstance(expression, str):
        raise SPDXExpressionError("Expected a string expression", 0)
    return _Parser(expression).parse()

def _normalize_terms(values: Iterable[str], field: str) -> frozenset[str]:
    if isinstance(values, str):
        raise TypeError(f"{field} must be a collection of license terms, not a string")
    normalized = set()
    for value in values:
        term = parse_spdx_expression(value)
        if not isinstance(term, LicenseTerm):
            raise ValueError(f"{field} entries must be single license terms: {value!r}")
        normalized.add(str(term).casefold())
    return frozenset(normalized)

@dataclass(frozen=True)
class LicensePolicy:
    """Configure exact terms to allow, deny, or send for copyleft review.

    An empty allowlist does not approve anything. The caller supplies the
    copyleft review list; this gate does not infer legal classifications.
    Deny takes precedence over review, and review takes precedence over allow.
    """

    allowlist: Iterable[str] = frozenset()
    denylist: Iterable[str] = frozenset()
    copyleft_review: Iterable[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, field, _normalize_terms(getattr(self, field), field))

class DecisionStatus(StrEnum):
    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

_SEVERITY = {DecisionStatus.ALLOW: 0, DecisionStatus.REVIEW: 1, DecisionStatus.DENY: 2}

@dataclass(frozen=True)
class LicenseDecision:
    status: DecisionStatus
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.status is DecisionStatus.ALLOW

def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> LicenseDecision:
    label = str(term)
    exact = label.casefold()
    base = term.identifier.casefold()
    for entries, status, reason in (
        (policy.denylist, DecisionStatus.DENY, "explicitly denied"),
        (policy.copyleft_review, DecisionStatus.REVIEW, "requires copyleft review"),
    ):
        if exact in entries:
            return LicenseDecision(status, (f"{label}: {reason}",))
        if base in entries:
            return LicenseDecision(status, (f"{label}: base license {term.identifier} {reason}",))
    if exact in policy.allowlist:
        return LicenseDecision(DecisionStatus.ALLOW, (f"{label}: allowlisted",))
    return LicenseDecision(DecisionStatus.DENY, (f"{label}: not allowlisted",))

def _evaluate(expression: Expression, policy: LicensePolicy) -> LicenseDecision:
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)

    decisions = [_evaluate(operand, policy) for operand in expression.operands]
    if isinstance(expression, AnyOf):
        # Prefer an allowed alternative, then one that can be reviewed. For
        # ties, report the first equally viable alternative in source order.
        return min(decisions, key=lambda decision: _SEVERITY[decision.status])

    worst = max(decisions, key=lambda decision: _SEVERITY[decision.status]).status
    return LicenseDecision(
        worst,
        tuple(reason for decision in decisions for reason in decision.reasons),
    )

def evaluate_expression(expression: str, policy: LicensePolicy) -> LicenseDecision:
    """Parse before evaluating any branch; invalid syntax raises SPDXExpressionError."""
    return _evaluate(parse_spdx_expression(expression), policy)

@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str
    version: str | None = None

@dataclass(frozen=True)
class ComponentDecision(LicenseDecision):
    component: Component

@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """Only fully approved inventories pass; pending review blocks the gate."""
        return all(decision.passed for decision in self.decisions)

def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate all components in input order, reporting invalid syntax as a denial."""
    decisions = []
    for component in components:
        try:
            decision = evaluate_expression(component.license_expression, policy)
        except SPDXExpressionError as error:
            decision = LicenseDecision(
                DecisionStatus.DENY, (f"Invalid SPDX expression: {error}",)
            )
        decisions.append(ComponentDecision(decision.status, decision.reasons, component))
    return GateReport(tuple(decisions))

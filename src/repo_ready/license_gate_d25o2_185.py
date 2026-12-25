"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed by a small recursive-descent parser following the SPDX
precedence rules (loosest to tightest): ``OR``, ``AND``, ``WITH``, then
parenthesised sub-expressions and license identifiers.  Operators are matched
case-sensitively, as the SPDX specification requires.

Policy evaluation yields one of three decisions per license term:

* ``allow``  - the license is on the allowlist;
* ``review`` - the license is a copyleft license that needs a human review;
* ``deny``   - the license is denylisted, unknown, or the expression is invalid.

``AND`` takes the strictest decision of its operands (every license applies),
while ``OR`` takes the most permissive one (the consumer may pick any).
Everything fails closed: unknown licenses and malformed expressions are denied.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "And",
    "Component",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

_MAX_DEPTH = 64
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9.-]+\+?$")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: all operands apply simultaneously."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(f"({op})" if isinstance(op, Or) else str(op) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any one operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(op) for op in self.operands)


Expression = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX license expression grammar.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" exception)?
        primary   := "(" or_expr ")" | license_id
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator or unexpected token {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        node = self._primary()
        if self._peek() != "WITH":
            return node
        self._pos += 1
        if not isinstance(node, License):
            raise LicenseExpressionError("WITH must follow a single license identifier")
        exception = self._identifier("exception")
        return License(node.identifier, exception)

    def _primary(self) -> Expression:
        if self._peek() != "(":
            return License(self._identifier("license"))
        self._pos += 1
        self._depth += 1
        if self._depth > _MAX_DEPTH:
            raise LicenseExpressionError(f"expression nested deeper than {_MAX_DEPTH} levels")
        node = self._or_expr()
        if self._peek() != ")":
            raise LicenseExpressionError("missing closing ')'")
        self._pos += 1
        self._depth -= 1
        return node

    def _identifier(self, kind: str) -> str:
        token = self._next()
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, found {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be upper-case")
        if not _IDENTIFIER_RE.match(token) or (kind == "exception" and token.endswith("+")):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        LicenseExpressionError: If the expression is empty, malformed, or uses
            an operator other than ``AND``, ``OR`` and ``WITH``.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


class Decision(str, Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


_SEVERITY = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


def _casefold_set(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; identifiers are compared case-insensitively.

    Attributes:
        allowlist: Licenses (or full ``"X WITH Y"`` terms) that are accepted.
        denylist: Licenses that are rejected; takes precedence over everything.
        copyleft_review: Licenses that are accepted only after manual review.
        allowed_exceptions: ``WITH`` exceptions that may qualify a license.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _casefold_set(getattr(self, name)))

    def decide(self, term: License) -> tuple[Decision, str]:
        """Return the decision and reason for a single license term."""
        full = str(term).casefold()
        base = term.identifier.casefold()
        if full in self.denylist or base in self.denylist:
            return Decision.DENY, f"{term} is denylisted"
        if term.exception is not None:
            if full in self.allowlist:
                return Decision.ALLOW, f"{term} is allowlisted"
            if term.exception.casefold() not in self.allowed_exceptions:
                return Decision.DENY, f"exception {term.exception} is not allowed"
        if base in self.allowlist:
            return Decision.ALLOW, f"{term} is allowlisted"
        if full in self.copyleft_review or base in self.copyleft_review:
            return Decision.REVIEW, f"{term} is copyleft and requires review"
        return Decision.DENY, f"{term} is not in the allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[Decision, str]:
    """Evaluate a parsed expression: ``AND`` is strictest, ``OR`` most permissive."""
    if isinstance(expression, License):
        return policy.decide(expression)
    results = [evaluate_expression(op, policy) for op in expression.operands]
    if isinstance(expression, And):
        return max(results, key=lambda result: _SEVERITY[result[0]])
    return min(results, key=lambda result: _SEVERITY[result[0]])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component."""

    component: Component
    decision: Decision
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory.

    ``status`` is ``"fail"`` if any component is denied, ``"review"`` if any
    needs review, and ``"pass"`` otherwise.
    """

    decisions: tuple[ComponentDecision, ...] = ()

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.REVIEW)

    @property
    def status(self) -> str:
        if self.denied:
            return "fail"
        if self.needs_review:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _as_component(item: Component | Mapping[str, str]) -> Component:
    if isinstance(item, Component):
        return item
    return Component(
        name=str(item.get("name", "")),
        version=str(item.get("version", "")),
        license=str(item.get("license", "")),
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component against ``policy``.

    Components with malformed license expressions are denied rather than
    raising, so one bad entry cannot hide the rest of the report.
    """
    decisions = []
    for item in components:
        component = _as_component(item)
        try:
            decision, reason = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as exc:
            decision, reason = Decision.DENY, f"malformed license expression: {exc}"
        decisions.append(ComponentDecision(component, decision, reason))
    return GateReport(tuple(decisions))

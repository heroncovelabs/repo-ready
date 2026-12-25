"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := term ("AND" term)*
    term      := "(" or_expr ")" | license ["WITH" exception]

Operators are the upper-case keywords ``AND``, ``OR`` and ``WITH``.  Anything
else that does not fit the grammar -- unbalanced parentheses, a dangling
operator, two identifiers in a row (such as ``MIT XOR Apache-2.0``) or a
character outside the SPDX identifier alphabet -- raises
:class:`LicenseExpressionError`.

:func:`evaluate` answers whether an expression is satisfiable given a
predicate on single licenses: ``AND`` needs every operand, ``OR`` any one.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  Each license term is rated ``allow``, ``review``
or ``deny``; ``AND`` keeps the worst rating of its operands and ``OR`` the
best.  The gate fails closed: a license on no list, a missing license or a
malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "PolicyReport",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from best to worst.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<bad>\S)")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _wrap(node: Expression) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"invalid character {match.group('bad')!r} at position {match.start()}")
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self._peek()!r}; expected AND, OR or end")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._identifier(self._advance(), "exception identifier"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def evaluate(expression: str | Expression, is_acceptable: Callable[[License], bool]) -> bool:
    """Return whether ``expression`` can be satisfied by acceptable licenses."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return is_acceptable(node)
    if isinstance(node, And):
        return all(evaluate(operand, is_acceptable) for operand in node.operands)
    return any(evaluate(operand, is_acceptable) for operand in node.operands)


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(str(parse_expression(entry)).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; matching is case-insensitive.

    Entries are license identifiers (``GPL-2.0-only``) or exception-qualified
    terms (``GPL-2.0-only WITH Classpath-exception-2.0``).  A term matching an
    exception-qualified entry is rated by that entry before its bare license
    identifier is considered.  Within one match level ``deny`` beats
    ``review``, which beats ``allow``.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def rate(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(license_)]
        if license_.exception is not None:
            keys.append(license_.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.deny:
                return DENY, f"{license_}: denied ({key} is on the denylist)"
            if folded in self.copyleft_review:
                return REVIEW, f"{license_}: needs copyleft review ({key})"
            if folded in self.allow:
                return ALLOW, f"{license_}: allowed ({key} is on the allowlist)"
        return DENY, f"{license_}: denied (not on the allowlist)"


@dataclass(frozen=True)
class Component:
    """A dependency with its declared SPDX license expression."""

    name: str
    version: str = ""
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component, with per-term reasons."""

    component: Component
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PolicyReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        return max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _rate_node(node: Expression, policy: LicensePolicy, reasons: list[str]) -> str:
    if isinstance(node, License):
        decision, reason = policy.rate(node)
        reasons.append(reason)
        return decision
    ratings = [_rate_node(operand, policy, reasons) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    return pick(ratings, key=_DECISION_RANK.__getitem__)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Rate one component; missing or malformed licenses are denied."""
    if component.license is None or not component.license.strip():
        return ComponentDecision(component, DENY, ("no license declared",))
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as exc:
        return ComponentDecision(component, DENY, (f"invalid license expression: {exc}",))
    reasons: list[str] = []
    decision = _rate_node(node, policy, reasons)
    return ComponentDecision(component, decision, tuple(reasons))


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> PolicyReport:
    """Apply ``policy`` to every component of an inventory."""
    return PolicyReport(tuple(evaluate_component(component, policy) for component in components))

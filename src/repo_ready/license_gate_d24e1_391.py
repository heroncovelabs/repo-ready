"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license-id [ "WITH" exception-id ] | "(" expression ")"

Operators must be upper case.  Anything else -- lower-case operators,
symbols such as ``&`` or ``/``, unbalanced parentheses, dangling operators,
two adjacent identifiers -- raises :class:`LicenseExpressionError`.

:func:`evaluate` reports whether an expression can be satisfied with a set of
accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` to every :class:`Component` and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component:

- each license term is ``deny`` (denylisted), ``review`` (copyleft-review
  list), ``allow`` (allowlisted) or ``deny`` when on no list (fail closed);
  a term ``X WITH Y`` listed verbatim takes precedence over its bare ``X``;
- ``AND`` takes the worst decision of its operands, ``OR`` the best;
- a missing or malformed expression is denied.

The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NoReturn

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseRef",
    "AndExpr",
    "OrExpr",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Lower rank is better; AND keeps the highest rank, OR the lowest.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseRef:
    """A license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpr:
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpr:
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = LicenseRef | AndExpr | OrExpr


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, LicenseRef) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if text[position:].strip() == "":
            break
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[0]
            raise LicenseExpressionError(
                f"unknown operator or character {offending!r} in {text!r}"
            )
        tokens.append(match.group(match.lastindex or 0))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._peek() is not None:
            self._fail(f"unexpected token {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            self._fail("unexpected end of expression")
        self._index += 1
        return token

    def _fail(self, message: str) -> NoReturn:
        raise LicenseExpressionError(f"{message} in {self._text!r}")

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                self._fail("expected ')'")
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseRef(license_id)
        self._index += 1
        return LicenseRef(license_id, self._identifier(self._next(), "exception"))

    def _identifier(self, token: str, what: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            self._fail(f"expected {what}, got {token!r}")
        if token.upper() in _OPERATORS:
            self._fail(f"unknown operator {token!r} (operators are upper case)")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising LicenseExpressionError."""
    return _Parser(text).parse()


def _as_node(expression: str | Node) -> Node:
    return parse_expression(expression) if isinstance(expression, str) else expression


def evaluate(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* is satisfiable with the *accepted* licenses.

    A term matches when its full text (``X WITH Y``) or its bare license
    identifier is accepted; matching is case-insensitive.
    """
    keys = {item.casefold() for item in accepted}

    def satisfied(node: Node) -> bool:
        if isinstance(node, LicenseRef):
            return str(node).casefold() in keys or node.license_id.casefold() in keys
        if isinstance(node, AndExpr):
            return all(satisfied(operand) for operand in node.operands)
        return any(satisfied(operand) for operand in node.operands)

    return satisfied(_as_node(expression))


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Entries are license identifiers or full ``X WITH Y`` terms, compared
    case-insensitively.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def classify(self, term: LicenseRef) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        for key in (str(term), term.license_id):
            folded = key.casefold()
            if folded in {entry.casefold() for entry in self.deny}:
                return DENY, f"{key} is denylisted"
            if folded in {entry.casefold() for entry in self.copyleft_review}:
                return REVIEW, f"{key} requires copyleft review"
            if folded in {entry.casefold() for entry in self.allow}:
                return ALLOW, f"{key} is allowlisted"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component and the terms that decided it."""

    name: str
    license: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseRef):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpr):
        # min() keeps the first of equally good options.
        return min(results, key=lambda result: _RANK[result[0]])
    worst = max(_RANK[decision] for decision, _ in results)
    decision = next(name for name, rank in _RANK.items() if rank == worst)
    return decision, tuple(reason for _, reasons in results for reason in reasons)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; missing or malformed licenses are denied."""
    if not component.license or not component.license.strip():
        return ComponentDecision(
            component.name, component.license, DENY, ("no license declared",)
        )
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(
            component.name, component.license, DENY, (f"invalid expression: {error}",)
        )
    decision, reasons = _decide(node, policy)
    return ComponentDecision(component.name, component.license, decision, reasons)


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy
) -> GateReport:
    """Apply *policy* to every component, preserving inventory order."""
    return GateReport(
        tuple(evaluate_component(component, policy) for component in components)
    )

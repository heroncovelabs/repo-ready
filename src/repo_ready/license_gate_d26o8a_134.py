"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed by a small recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``; parentheses override). Anything the parser does not understand raises
:class:`LicenseExpressionError` so that callers fail closed.

Grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" IDENTIFIER)?
    primary    := IDENTIFIER | "(" expression ")"

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Union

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

_OPERATORS = ("AND", "OR", "WITH")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


class Decision(Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


_SEVERITY = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by an exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand's terms must be satisfied."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(f"({op})" if isinstance(op, Or) else str(op) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the recipient may choose any one operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(op) for op in self.operands)


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "LPAREN", "RPAREN", "OP" or "ID"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if char.isspace():
            index += 1
        elif char == "(":
            tokens.append(_Token("LPAREN", char, index))
            index += 1
        elif char == ")":
            tokens.append(_Token("RPAREN", char, index))
            index += 1
        else:
            match = _IDENTIFIER.match(expression, index)
            if match is None:
                raise LicenseExpressionError(
                    f"unknown operator or character {char!r} at position {index}"
                )
            word = match.group()
            if word in _OPERATORS:
                tokens.append(_Token("OP", word, index))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {word!r} at position {index}; "
                    f"operators must be uppercase"
                )
            else:
                tokens.append(_Token("ID", word, index))
            index = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise LicenseExpressionError(
                f"unexpected {leftover.value!r} at position {leftover.position}"
            )
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "OP" and token.value == operator:
            self._index += 1
            return True
        return False

    def _expect(self, kind: str, description: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {description} at end of expression")
        if token.kind != kind:
            raise LicenseExpressionError(
                f"expected {description} but found {token.value!r} "
                f"at position {token.position}"
            )
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._peek()
        node = self._primary()
        if self._accept_operator("WITH"):
            if not isinstance(node, License):
                raise LicenseExpressionError(
                    f"WITH must follow a license identifier (position {token.position})"
                )
            exception = self._expect("ID", "exception identifier")
            node = License(node.identifier, exception.value)
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "LPAREN":
            self._index += 1
            node = self._expression()
            self._expect("RPAREN", "')'")
            return node
        return License(self._expect("ID", "license identifier").value)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        LicenseExpressionError: if the expression is empty, malformed, or uses
            an operator other than uppercase ``AND``, ``OR`` and ``WITH``.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(expression)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License policy applied to each identifier in an expression.

    Lookup order for a license term: the denylist (by full ``X WITH Y`` term
    or bare identifier) wins, then an explicitly allowed full term, then the
    copyleft-review set, then the allowlist. Anything else is denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def decide(self, license_: License) -> tuple[Decision, str]:
        term = str(license_)
        identifier = license_.identifier
        if term in self.denylist or identifier in self.denylist:
            return Decision.DENY, f"{term} is denylisted"
        if license_.exception is not None and term in self.allowlist:
            return Decision.ALLOW, f"{term} is allowlisted"
        if identifier in self.copyleft_review:
            return Decision.REVIEW, f"{term} is copyleft and requires review"
        if identifier in self.allowlist:
            return Decision.ALLOW, f"{term} is allowlisted"
        return Decision.DENY, f"{term} is not in the allowlist"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[Decision, list[str]]:
    """Evaluate a parsed expression against ``policy``.

    ``AND`` takes the most restrictive operand decision; ``OR`` takes the most
    permissive one, since the recipient may choose that option.
    """
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, [reason]
    results = [evaluate_expression(op, policy) for op in node.operands]
    pick = max if isinstance(node, And) else min
    decision = pick((result[0] for result in results), key=_SEVERITY.__getitem__)
    reasons = [
        reason
        for result_decision, result_reasons in results
        if result_decision is decision
        for reason in result_reasons
    ]
    return decision, reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component."""

    component: Component
    decision: Decision
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory. Passes only if all allowed."""

    decisions: tuple[ComponentDecision, ...] = field(default=())

    def _with(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision is decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.REVIEW)

    @property
    def passed(self) -> bool:
        return all(item.decision is Decision.ALLOW for item in self.decisions)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Gate every component on ``policy``.

    Components with malformed expressions are denied (fail-closed) with the
    parse error as the reason rather than aborting the whole inventory.
    """
    decisions = []
    for component in components:
        try:
            node = parse_expression(component.license_expression)
        except LicenseExpressionError as error:
            decision, reasons = Decision.DENY, [f"invalid license expression: {error}"]
        else:
            decision, reasons = evaluate_expression(node, policy)
        decisions.append(ComponentDecision(component, decision, tuple(reasons)))
    return GateReport(tuple(decisions))

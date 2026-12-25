"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for the
grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are the
upper-case words ``AND``, ``OR`` and ``WITH``; anything else where an operator
is expected (``XOR``, ``and``, a bare second identifier, ``&``...) raises
:class:`LicenseExpressionError`, as do unbalanced parentheses and missing
operands.

A :class:`LicensePolicy` sorts licenses into three lists.  Each license term
gets a decision, checked in this order (identifiers match case-insensitively,
and a ``WITH`` term is looked up as ``"<id> WITH <exception>"`` first, then as
its bare license id):

- ``deny``: on the denylist;
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist;
- ``deny``: on no list at all (fail-closed).

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  :func:`evaluate_inventory` applies a policy to every
component and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component; a missing or malformed license
expression denies the component.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = LicenseTerm | AndExpression | OrExpression


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "word" or "end"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        kind = match.lastgroup
        assert kind is not None
        if kind == "bad":
            raise LicenseExpressionError(
                f"invalid character {match.group(kind)!r} at position {match.start(kind)}"
            )
        tokens.append(_Token(kind, match.group(kind), match.start(kind)))
        position = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token.kind != "end":
            if token.value == ")":
                raise LicenseExpressionError(f"unbalanced ')' at position {token.position}")
            raise LicenseExpressionError(
                f"unknown operator {token.value!r} at position {token.position}"
            )
        return expression

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "word" and token.value == operator:
            self._index += 1
            return True
        return False

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._advance()
        if token.value == "(":
            expression = self._or_expr()
            closing = self._advance()
            if closing.value != ")":
                raise LicenseExpressionError(
                    f"expected ')' at position {closing.position} to close '(' "
                    f"at position {token.position}"
                )
            return expression
        identifier = self._identifier(token, "license identifier")
        if self._accept_operator("WITH"):
            exception = self._identifier(self._advance(), "exception identifier")
            return LicenseTerm(identifier, exception)
        return LicenseTerm(identifier)

    @staticmethod
    def _identifier(token: _Token, expected: str) -> str:
        if token.kind != "word" or token.value in _OPERATORS:
            found = "end of expression" if token.kind == "end" else repr(token.value)
            raise LicenseExpressionError(
                f"expected {expected} at position {token.position}, found {found}"
            )
        return token.value


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries may be bare ids or ``"<id> WITH <exception>"``."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, term: LicenseTerm) -> Evaluation:
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            if key in self.denylist:
                return Evaluation("deny", f"{term} is denylisted")
            if key in self.copyleft_review:
                return Evaluation("review", f"{term} requires copyleft review")
            if key in self.allowlist:
                return Evaluation("allow", f"{term} is allowlisted")
        return Evaluation("deny", f"{term} is not on the allowlist")


@dataclass(frozen=True)
class Evaluation:
    decision: str
    reason: str


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Evaluation:
    """Decide an expression: ``AND`` keeps the worst operand, ``OR`` the best."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return policy.decide(expression)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, AndExpression) else min
    return pick(results, key=lambda result: _DECISION_RANK[result.decision])


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_DECISION_RANK[d.decision] for d in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        return ComponentDecision(component.name, component.license, "deny", "no license declared")
    try:
        result = evaluate_expression(component.license, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(
            component.name, component.license, "deny", f"invalid license expression: {error}"
        )
    return ComponentDecision(component.name, component.license, result.decision, result.reason)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str | None]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; mappings need ``name`` and ``license`` keys."""
    decisions = []
    for component in components:
        if isinstance(component, Mapping):
            component = Component(str(component["name"]), component.get("license"))
        decisions.append(_decide_component(component, policy))
    return GateReport(tuple(decisions))

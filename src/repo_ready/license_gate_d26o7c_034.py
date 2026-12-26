"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
case-sensitive; anything that is not ``AND``, ``OR`` or ``WITH`` where an
operator is expected, an unbalanced parenthesis, a dangling operator or an
unexpected character raises :class:`LicenseExpressionError` -- malformed input
is never guessed at.

:func:`evaluate_inventory` checks each component's declared expression against
a :class:`LicensePolicy`.  Every license term gets one of the
:data:`DECISIONS`, ordered from least to most restrictive:

- ``allow``: the term is on the allowlist;
- ``review``: the term is on the copyleft-review list;
- ``deny``: the term is on the denylist, or on no list at all (fail-closed).

A term ``X WITH E`` is looked up as the whole ``"X WITH E"`` first, then as
``X``; within one key the denylist wins over the allowlist, which wins over
the review list.  Identifiers match case-insensitively.  ``OR`` lets the
consumer pick the least restrictive operand and ``AND`` imposes the most
restrictive one.  A component with a missing or malformed expression is
denied.  The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)

_KEYWORDS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)")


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
class Compound:
    """Two or more operands joined by ``AND`` or ``OR``."""

    operator: str
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        parts = (
            f"({operand})" if isinstance(operand, Compound) else str(operand)
            for operand in self.operands
        )
        return f" {self.operator} ".join(parts)


Expression = Union[License, Compound]


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "word" or "end"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        kind = match.lastgroup or "word"
        tokens.append(_Token(kind, match.group(), position))
        position = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_keyword(self, keyword: str) -> bool:
        token = self._peek()
        if token.kind == "word" and token.text == keyword:
            self._index += 1
            return True
        return False

    def parse(self) -> Expression:
        expression = self._expression()
        token = self._peek()
        if token.kind == "word":
            raise LicenseExpressionError(
                f"unknown operator {token.text!r} at position {token.position}"
            )
        if token.kind != "end":
            raise LicenseExpressionError(
                f"unexpected {token.text!r} at position {token.position}"
            )
        return expression

    def _expression(self) -> Expression:
        return self._binary("OR", self._and_expression)

    def _and_expression(self) -> Expression:
        return self._binary("AND", self._primary)

    def _binary(self, operator: str, operand) -> Expression:
        operands = [operand()]
        while self._accept_keyword(operator):
            operands.append(operand())
        if len(operands) == 1:
            return operands[0]
        return Compound(operator, tuple(operands))

    def _primary(self) -> Expression:
        token = self._advance()
        if token.kind == "paren" and token.text == "(":
            expression = self._expression()
            closing = self._peek()
            if closing.kind == "paren" and closing.text == ")":
                self._advance()
                return expression
            if closing.kind == "word":
                raise LicenseExpressionError(
                    f"unknown operator {closing.text!r} at position {closing.position}"
                )
            raise LicenseExpressionError(
                f"missing ')' for '(' at position {token.position}"
            )
        identifier = self._identifier(token, "license identifier")
        if self._accept_keyword("WITH"):
            exception = self._identifier(self._advance(), "exception identifier")
            if exception.endswith("+"):
                raise LicenseExpressionError(
                    f"exception {exception!r} cannot use '+'"
                )
            return License(identifier, exception)
        return License(identifier)

    @staticmethod
    def _identifier(token: _Token, expected: str) -> str:
        if token.kind == "end":
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        if token.kind != "word" or token.text in _KEYWORDS:
            raise LicenseExpressionError(
                f"expected {expected}, got {token.text!r} at position {token.position}"
            )
        return token.text


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"expression must be a string, got {type(text).__name__}"
        )
    if not text.strip():
        raise LicenseExpressionError("expression is empty")
    return _Parser(text).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are ids or ``"ID WITH exception"`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, license: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        keys = [str(license)]
        if license.exception is not None:
            keys.append(license.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return DENY, f"{key} is on the denylist"
            if folded in self.allowlist:
                return ALLOW, f"{key} is on the allowlist"
            if folded in self.copyleft_review:
                return REVIEW, f"{key} requires copyleft review"
        return DENY, f"{license} is not on any policy list"


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the term reasons that produced it."""

    decision: str
    reasons: tuple[str, ...]


def _rank(decision: str) -> int:
    return DECISIONS.index(decision)


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Evaluation:
    """Evaluate an expression (parsed or text) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return Evaluation(decision, (reason,))
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if expression.operator == "OR":
        return min(results, key=lambda result: _rank(result.decision))
    decision = max((result.decision for result in results), key=_rank)
    reasons = tuple(reason for result in results for reason in result.reasons)
    return Evaluation(decision, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> str:
        """The most restrictive component decision (``allow`` when empty)."""
        return max((c.decision for c in self.components), key=_rank, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one inventory record with ``name``, ``version`` and ``license``."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    expression = raw if isinstance(raw, str) else ""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(name, version, expression, DENY, ("no license declared",))
    try:
        parsed = parse_expression(raw)  # type: ignore[arg-type]
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"invalid license expression: {error}",)
        )
    result = evaluate_expression(parsed, policy)
    return ComponentDecision(name, version, expression, result.decision, result.reasons)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory, in input order."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

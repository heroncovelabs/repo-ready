"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and-expr ("OR" and-expr)*
    and-expr   := with-expr ("AND" with-expr)*
    with-expr  := primary ["WITH" exception-id]
    primary    := "(" expression ")" | license-id

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive, as the SPDX specification requires.  Anything
that does not fit the grammar (unbalanced parentheses, a dangling operator,
an unknown operator such as ``XOR`` or ``and``, stray characters) raises
:class:`LicenseExpressionError`; nothing is ever guessed.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  Each license yields one of :data:`DECISIONS`:

- ``deny`` when it is denylisted or not allowlisted at all;
- ``review`` when it is in the copyleft-review list;
- ``allow`` when it is allowlisted.

A ``LICENSE WITH EXCEPTION`` pair is first looked up as a whole, so a policy
can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while reviewing plain
``GPL-2.0-only``; otherwise the bare license decides.  ``AND`` takes the
strictest decision of its operands and ``OR`` the most lenient one, since the
licensee may pick any alternative.  A component whose expression cannot be
parsed is denied (fail-closed).  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicenseId",
    "LicensePolicy",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])"
    r"|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)"
    r"|(?P<other>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseId:
    """A single license, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"{_render(self.left)} AND {_render(self.right)}"


@dataclass(frozen=True)
class OrExpression:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"{self.left} OR {self.right}"


Expression = Union[LicenseId, AndExpression, OrExpression]


def _render(operand: Expression) -> str:
    """Render an ``AND`` operand, parenthesising a nested ``OR``."""
    if isinstance(operand, OrExpression):
        return f"({operand})"
    return str(operand)


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op", "id" or "end"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        start = match.start(match.lastgroup)
        value = match.group(match.lastgroup)
        if match.lastgroup == "paren":
            tokens.append(_Token(value, value, start))
        elif match.lastgroup == "word":
            tokens.append(_Token("op" if value in _OPERATORS else "id", value, start))
        else:
            raise LicenseExpressionError(f"unexpected character {value!r}", start)
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty license expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token.kind == ")":
            raise LicenseExpressionError("unbalanced ')'", token.position)
        if token.kind != "end":
            raise _unexpected(token)
        return expression

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _parse_or(self) -> Expression:
        expression = self._parse_and()
        while self._accept_operator("OR"):
            expression = OrExpression(expression, self._parse_and())
        return expression

    def _parse_and(self) -> Expression:
        expression = self._parse_with()
        while self._accept_operator("AND"):
            expression = AndExpression(expression, self._parse_with())
        return expression

    def _parse_with(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._advance()
            if closing.kind == "id":
                raise _unexpected(closing)
            if closing.kind != ")":
                raise LicenseExpressionError("expected ')'", closing.position)
            if self._peek().kind == "op" and self._peek().value == "WITH":
                raise LicenseExpressionError(
                    "WITH must follow a license identifier", self._peek().position
                )
            return expression
        if token.kind != "id":
            raise LicenseExpressionError(
                f"expected a license identifier, found {_describe(token)}", token.position
            )
        if not self._accept_operator("WITH"):
            return LicenseId(token.value)
        exception = self._advance()
        if exception.kind != "id":
            raise LicenseExpressionError(
                f"expected an exception identifier, found {_describe(exception)}",
                exception.position,
            )
        return LicenseId(token.value, exception.value)


def _describe(token: _Token) -> str:
    return "end of expression" if token.kind == "end" else repr(token.value)


def _unexpected(token: _Token) -> LicenseExpressionError:
    if token.kind == "id":
        return LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
    return LicenseExpressionError(f"unexpected {_describe(token)}", token.position)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries may be bare ids or ``LICENSE WITH EXCEPTION`` pairs."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, license_id: LicenseId) -> Evaluation:
        """Decide a single license; the full ``WITH`` pair wins over the bare id."""
        keys = [str(license_id)]
        if license_id.exception is not None:
            keys.append(license_id.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return Evaluation("deny", (f"{key}: denylisted",))
            if folded in self.copyleft_review:
                return Evaluation("review", (f"{key}: requires copyleft review",))
            if folded in self.allowlist:
                return Evaluation("allow", (f"{key}: allowlisted",))
        return Evaluation("deny", (f"{license_id}: not in allowlist",))


@dataclass(frozen=True)
class Evaluation:
    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> Evaluation:
    """Evaluate a parsed expression: ``AND`` is strictest, ``OR`` most lenient."""
    if isinstance(expression, LicenseId):
        return policy.decide(expression)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    if isinstance(expression, AndExpression):
        decision = max(left.decision, right.decision, key=_DECISION_RANK.__getitem__)
        return Evaluation(decision, left.reasons + right.reasons)
    if _DECISION_RANK[right.decision] < _DECISION_RANK[left.decision]:
        return right
    return left


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """Strictest component decision mapped to ``pass``, ``review`` or ``fail``."""
        worst = max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component; unparseable expressions are denied."""
    decisions = []
    for component in components:
        try:
            expression = parse_expression(component.license_expression)
        except LicenseExpressionError as error:
            evaluation = Evaluation("deny", (f"invalid license expression: {error}",))
        else:
            evaluation = evaluate_expression(expression, policy)
        decisions.append(ComponentDecision(component, evaluation.decision, evaluation.reasons))
    return GateReport(tuple(decisions))

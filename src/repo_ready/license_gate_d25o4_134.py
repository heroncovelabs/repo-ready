"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX precedence rules (``WITH`` binds tighter than ``AND``, which binds
tighter than ``OR``; parentheses override both)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

Operators may be written all-uppercase or all-lowercase.  Anything else that
does not fit the grammar (unbalanced parentheses, a dangling or unknown
operator such as ``XOR``, stray characters) raises
:class:`LicenseExpressionError`.

:func:`evaluate_gate` checks a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

1. ``deny`` when the term (``ID`` or ``ID WITH EXCEPTION``) is denylisted;
2. ``allow`` when the full ``ID WITH EXCEPTION`` term is allowlisted;
3. ``review`` when the license is in the copyleft-review list;
4. ``allow`` when the license is allowlisted;
5. ``deny`` otherwise: unknown licenses fail closed.

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  Malformed or missing expressions are denied.  Identifiers
match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NoReturn, Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_gate",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9][A-Za-z0-9.-]*\+?$")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression; callers must treat it as a failure."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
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
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word"):
            word = match.group("word")
            if word.upper() in _OPERATORS and word in (word.upper(), word.lower()):
                tokens.append(_Token("op", word.upper(), start))
            else:
                tokens.append(_Token("id", word, start))
        else:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r} at position {start}")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            self._unexpected(token)
        return expression

    @staticmethod
    def _unexpected(token: _Token) -> NoReturn:
        # An identifier where an operator belongs is an unknown operator (e.g. ``XOR``).
        if token.kind == "id":
            raise LicenseExpressionError(f"unknown operator {token.value!r} at position {token.position}")
        raise LicenseExpressionError(f"unexpected {token.value!r} at position {token.position}")

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _expect(self, kind: str, what: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} but expression ended")
        if token.kind != kind:
            raise LicenseExpressionError(f"expected {what} but found {token.value!r} at position {token.position}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._accept_operator("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            expression = self._parse_or()
            token = self._peek()
            if token is None:
                raise LicenseExpressionError("expected ')' but expression ended")
            if token.kind != ")":
                self._unexpected(token)
            self._index += 1
            return expression
        license_id = self._identifier("license identifier")
        exception = self._identifier("exception identifier") if self._accept_operator("WITH") else None
        return LicenseTerm(license_id, exception)

    def _identifier(self, what: str) -> str:
        token = self._expect("id", what)
        if not _IDENTIFIER_RE.match(token.value):
            raise LicenseExpressionError(f"invalid {what} {token.value!r} at position {token.position}")
        return token.value


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``ID WITH EXCEPTION`` terms) per policy list."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        full = str(term).casefold()
        base = term.license_id.casefold()
        if full in self.denylist or base in self.denylist:
            return "deny", f"{term} is denylisted"
        if term.exception is not None and full in self.allowlist:
            return "allow", f"{term} is allowlisted"
        if base in self.copyleft_review:
            return "review", f"{term} is copyleft and requires review"
        if base in self.allowlist:
            return "allow", f"{term} is allowlisted"
        return "deny", f"{term} is not in the allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)``: ``AND`` takes the strictest, ``OR`` the most lenient."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, AndExpression):
        return max(results, key=lambda result: _DECISION_RANK[result[0]])
    return min(results, key=lambda result: _DECISION_RANK[result[0]])


@dataclass(frozen=True)
class Component:
    """An inventory entry: a dependency and its declared SPDX license expression."""

    name: str
    version: str = ""
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component."""

    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only when every component is allowed."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """The strictest decision across components (``allow`` for an empty inventory)."""
        return max((item.decision for item in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if component.license is None or not component.license.strip():
        return ComponentDecision(component, "deny", "no license declared")
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", f"malformed license expression: {error}")
    decision, reason = evaluate_expression(expression, policy)
    return ComponentDecision(component, decision, reason)


def evaluate_gate(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))

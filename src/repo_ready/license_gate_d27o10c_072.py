"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser implementing::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license_id [ "WITH" exception_id ]
                | "(" expression ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are
case-sensitive (upper case only).  Anything else -- unbalanced parentheses,
dangling or lower-case operators, unknown symbols such as ``&`` or ``|``, or
two terms with no operator between them -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term gets a decision (see :data:`DECISIONS`):

- ``deny`` if it is on the denylist;
- ``allow`` if it is on the allowlist;
- ``review`` if it is on the copyleft-review list;
- ``deny`` otherwise (unknown licenses fail closed).

A policy entry may name a bare license (``GPL-2.0-only``) or a license with an
exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the more specific
entry wins.  ``AND`` takes the strictest decision of its operands, ``OR`` the
most permissive one.  A component with a missing or malformed expression is
denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import NoReturn, Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most permissive to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_IDENTIFIER = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_TOKEN = re.compile(r"\s*(?:(\()|(\))|([^\s()]+))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _wrap(node: Expression, kind: type) -> str:
    return f"({node})" if isinstance(node, kind) else str(node)


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        start = match.start(match.lastindex or 0)
        if match.group(1):
            tokens.append(_Token("(", "(", start))
        elif match.group(2):
            tokens.append(_Token(")", ")", start))
        else:
            word = match.group(3)
            if word in _OPERATORS:
                tokens.append(_Token("op", word, start))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"operator {word!r} must be upper case", expression, start
                )
            elif _IDENTIFIER.fullmatch(word):
                tokens.append(_Token("id", word, start))
            else:
                raise LicenseExpressionError(
                    f"unknown operator or invalid identifier {word!r}", expression, start
                )
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self.expression = expression
        self.tokens = _tokenize(expression)
        self.index = 0

    def parse(self) -> Expression:
        if not self.tokens:
            raise LicenseExpressionError("empty expression", self.expression, 0)
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == ")":
                self._fail("unbalanced ')'", token)
            self._fail(f"expected operator, got {token.value!r}", token)
        return node

    def _peek(self) -> _Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self.index += 1
            return True
        return False

    def _fail(self, message: str, token: _Token | None) -> NoReturn:
        position = token.position if token is not None else len(self.expression)
        raise LicenseExpressionError(message, self.expression, position)

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._peek()
        if token is None:
            self._fail("unexpected end of expression", None)
        self.index += 1
        if token.kind == "(":
            node = self._or_expr()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                self._fail("expected ')'", closing)
            self.index += 1
            return node
        if token.kind != "id":
            self._fail(f"expected license identifier, got {token.value!r}", token)
        if not self._accept_operator("WITH"):
            return License(token.value)
        exception = self._peek()
        if exception is None or exception.kind != "id":
            self._fail("expected exception identifier after 'WITH'", exception)
        self.index += 1
        return License(token.value, exception.value)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def evaluate(node: Expression, decide: Callable[[License], str]) -> str:
    """Combine per-license decisions: ``AND`` is strictest, ``OR`` most permissive."""
    if isinstance(node, License):
        return decide(node)
    decisions = [evaluate(operand, decide) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    return pick(decisions, key=_DECISION_RANK.__getitem__)


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    normalized = set()
    for entry in entries:
        node = parse_expression(entry)
        if not isinstance(node, License):
            raise ValueError(f"policy entry must be a single license, got {entry!r}")
        normalized.add(str(node).casefold())
    return frozenset(normalized)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_normalize(allow), _normalize(deny), _normalize(review))

    def decide(self, term: License) -> str:
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            if key in self.deny:
                return "deny"
            if key in self.allow:
                return "allow"
            if key in self.review:
                return "review"
        return "deny"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component, with one reason per license term."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if nothing is denied."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == "deny")

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == "review")

    @property
    def passed(self) -> bool:
        return not self.denied


def evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; missing or malformed expressions are denied."""
    if not expression.strip():
        return ComponentDecision(name, expression, "deny", ("no license declared",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", (f"invalid expression: {error}",))
    reasons: list[str] = []

    def decide(term: License) -> str:
        decision = policy.decide(term)
        reasons.append(f"{term}: {decision}")
        return decision

    return ComponentDecision(name, expression, evaluate(node, decide), tuple(reasons))


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components given as mappings with ``name`` and ``license`` keys."""
    return GateReport(
        tuple(
            evaluate_component(str(component["name"]), str(component.get("license") or ""), policy)
            for component in components
        )
    )

"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive; license identifiers match case-insensitively.
Anything that does not fit the grammar - unbalanced parentheses, dangling or
unknown operators, stray characters - raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each.
Every license leaf is decided as follows (first match wins):

1. ``deny``: the license is on the denylist;
2. ``review``: the license is on the copyleft-review list;
3. ``allow``: the license is on the allowlist;
4. ``deny``: anything else (fail-closed).

A ``License WITH Exception`` leaf is first looked up as a whole, so policies
can list e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` directly.
Otherwise the exception must be in ``accepted_exceptions`` (else ``deny``)
and the base license decides.  ``OR`` takes the most permissive alternative,
``AND`` the most restrictive operand.  A component whose expression is
missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression; ``position`` is a character offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Node, ...]


Node = Union[License, And, Or]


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
        if match is None:  # only trailing whitespace is left
            break
        position = match.end()
        start = match.start(match.lastgroup)
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r}", start)
        if match.group("paren") is not None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
            continue
        word = match.group("word")
        if word in _OPERATORS:
            tokens.append(_Token("op", word, start))
        elif word.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {word!r} must be upper case", start)
        else:
            tokens.append(_Token("id", word, start))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self, description: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {description}", len(self._text))
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._accept_operator("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._term()]
        while self._accept_operator("AND"):
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Node:
        token = self._advance("a license or '('")
        if token.kind == "(":
            node = self._expression()
            closing = self._advance("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(f"expected ')' but got {closing.value!r}", closing.position)
            return node
        if token.kind != "id":
            raise LicenseExpressionError(f"expected a license but got {token.value!r}", token.position)
        if not self._accept_operator("WITH"):
            return License(token.value)
        exception = self._advance("an exception after 'WITH'")
        if exception.kind != "id":
            raise LicenseExpressionError(
                f"expected an exception but got {exception.value!r}", exception.position
            )
        return License(token.value, exception.value)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.strip().lower() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; entries match case-insensitively."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    accepted_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "accepted_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def _lookup(self, identifier: str) -> tuple[str, str] | None:
        key = identifier.lower()
        if key in self.deny:
            return "deny", f"{identifier} is denylisted"
        if key in self.copyleft_review:
            return "review", f"{identifier} requires copyleft review"
        if key in self.allow:
            return "allow", f"{identifier} is allowlisted"
        return None

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license leaf."""
        if license_.exception is not None:
            whole = self._lookup(str(license_))
            if whole is not None:
                return whole
            if license_.exception.lower() not in self.accepted_exceptions:
                return "deny", f"exception {license_.exception} is not accepted"
        return self._lookup(license_.identifier) or (
            "deny",
            f"{license_.identifier} is not on the allowlist",
        )


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, License):
        return policy.decide(node)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """The most restrictive decision: ``allow``, ``review`` or ``deny``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expression = component.license
    if expression is None or not expression.strip():
        return ComponentDecision(component.name, expression, "deny", "no license declared")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(component.name, expression, "deny", f"invalid expression: {error}")
    decision, reason = evaluate_expression(node, policy)
    return ComponentDecision(component.name, expression, decision, reason)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str | None]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; mappings need ``name`` and ``license`` keys."""
    decisions = []
    for item in components:
        component = item if isinstance(item, Component) else Component(item["name"], item.get("license"))
        decisions.append(_decide_component(component, policy))
    return GateReport(tuple(decisions))

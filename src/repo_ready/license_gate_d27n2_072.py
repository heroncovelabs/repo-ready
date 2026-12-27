"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

Operators may be written in upper or lower case, as SPDX allows.  Anything
else (an unknown operator such as ``XOR``, a stray character, unbalanced
parentheses, a dangling operator, ...) raises
:class:`LicenseExpressionError`: the parser never guesses.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

1. ``deny`` when its identifier (or full ``id WITH exception`` term) is on
   the denylist;
2. ``allow`` when the full ``id WITH exception`` term is on the allowlist;
3. ``review`` when its identifier is on the copyleft-review list;
4. ``allow`` when its identifier is on the allowlist;
5. ``deny`` otherwise: unlisted licenses fail closed.

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  A component whose expression is missing or malformed is
denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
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

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:([()])|([^\s()]+))")
_LICENSE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*(?::[A-Za-z0-9][A-Za-z0-9.\-]*)?\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


class LicenseExpressionError(ValueError):
    """A license expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Both operands apply."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator", "word" or "end"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.end() == position:
            break
        paren, word = match.groups()
        start = match.start(1) if paren else match.start(2)
        if paren:
            tokens.append(_Token(paren, paren, start))
        elif word in _OPERATORS or (word.upper() in _OPERATORS and word == word.lower()):
            tokens.append(_Token("operator", word.upper(), start))
        elif word.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {word!r} (use upper or lower case)", start)
        else:
            tokens.append(_Token("word", word, start))
        position = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _next(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def parse(self) -> Node:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty expression", 0)
        node = self._expression()
        token = self._peek()
        if token.kind == ")":
            raise LicenseExpressionError("unbalanced ')'", token.position)
        self._expect_operator_slot(token, "end")
        return node

    @staticmethod
    def _expect_operator_slot(token: _Token, kind: str) -> None:
        """Fail unless ``token`` (found where an operator could appear) is of ``kind``."""
        if token.kind == "word":
            raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
        if token.kind != kind:
            expected = "end of expression" if kind == "end" else f"{kind!r}"
            raise LicenseExpressionError(f"expected {expected}, got {token.value or 'end'!r}", token.position)

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._accept_operator("OR"):
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._accept_operator("AND"):
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._next()
        if token.kind == "(":
            node = self._expression()
            self._expect_operator_slot(self._next(), ")")
            return node
        if token.kind != "word":
            raise LicenseExpressionError(f"expected a license, got {token.value or 'end'!r}", token.position)
        if not _LICENSE_ID_RE.fullmatch(token.value):
            raise LicenseExpressionError(f"invalid license identifier {token.value!r}", token.position)
        if not self._accept_operator("WITH"):
            return License(token.value)
        exception = self._next()
        if exception.kind != "word" or not _EXCEPTION_ID_RE.fullmatch(exception.value):
            raise LicenseExpressionError(
                f"expected an exception after WITH, got {exception.value or 'end'!r}", exception.position
            )
        return License(token.value, exception.value)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``id WITH exception`` terms) per policy list."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        identifier = license_.identifier.casefold()
        term = str(license_).casefold()
        if identifier in self.deny or term in self.deny:
            return "deny", f"{license_} is denylisted"
        if license_.exception is not None and term in self.allow:
            return "allow", f"{license_} is allowlisted"
        if identifier in self.copyleft_review:
            return "review", f"{license_} requires copyleft review"
        if identifier in self.allow:
            return "allow", f"{license_} is allowlisted"
        return "deny", f"{license_} is not allowlisted"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, License):
        return policy.decide(node)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    pick = max if isinstance(node, And) else min
    return pick(left, right, key=lambda result: _DECISION_RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The strictest component decision mapped to ``pass``, ``review`` or ``fail``."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    if not expression.strip():
        return ComponentDecision(name, expression, "deny", "no license declared")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", f"malformed expression: {error}")
    decision, reason = evaluate_expression(node, policy)
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Decide every component (a mapping with ``name`` and ``license``) under ``policy``."""
    return GateReport(
        tuple(
            _decide_component(component.get("name", ""), component.get("license") or "", policy)
            for component in components
        )
    )

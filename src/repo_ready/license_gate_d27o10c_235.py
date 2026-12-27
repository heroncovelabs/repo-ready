"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser:

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := LICENSE_ID [ "WITH" EXCEPTION_ID ] | "(" expression ")"

``AND`` binds tighter than ``OR``; ``WITH`` attaches only to a license id.
Malformed input raises :class:`SPDXSyntaxError`; an unrecognised operator
word raises :class:`UnknownOperatorError` (a subclass of it). Both are
fail-closed: nothing is evaluated from a partially parsed expression.

Policy decisions per license (or ``LICENSE WITH EXCEPTION`` as a whole):
deny when on the denylist or on no list, review when on the copyleft review
list, allow when on the allowlist. The denylist takes precedence over the
other lists. Combination: OR keeps the best decision, AND keeps the worst.
Ids are matched case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Union

__all__ = [
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "Decision",
    "License",
    "And",
    "Or",
    "Node",
    "parse_expression",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class UnknownOperatorError(SPDXSyntaxError):
    """Raised when a word in operator position is not AND, OR or WITH."""


class Decision(IntEnum):
    """Ordered so that ALLOW < REVIEW < DENY (lower is better)."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2


# ---------------------------------------------------------------- AST nodes


@dataclass(frozen=True)
class License:
    license_id: str
    exception: str | None = None  # set for "<id> WITH <exception>"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]

# ---------------------------------------------------------------- tokenizer

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-+:_]*)
  | (?P<bad>.)
    """,
    re.VERBOSE,
)

_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "id", "op", "lparen", "rparen", "end"
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for m in _TOKEN_RE.finditer(text):
        kind = m.lastgroup
        value = m.group()
        if kind == "ws":
            continue
        if kind == "bad":
            raise SPDXSyntaxError(
                f"unexpected character {value!r} at position {m.start()} in {text!r}"
            )
        if kind == "word":
            if value.upper() in _OPERATORS:
                tokens.append(_Token("op", value.upper(), m.start()))
            else:
                tokens.append(_Token("id", value, m.start()))
        else:
            tokens.append(_Token(kind, value, m.start()))
    tokens.append(_Token("end", "", len(text)))
    return tokens


# ---------------------------------------------------------------- parser


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._i = 0

    def _peek(self) -> _Token:
        return self._tokens[self._i]

    def _advance(self) -> _Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def _error(self, message: str, tok: _Token) -> SPDXSyntaxError:
        where = "end of expression" if tok.kind == "end" else f"{tok.text!r} at position {tok.pos}"
        return SPDXSyntaxError(f"{message} ({where}) in {self._text!r}")

    def parse(self) -> Node:
        if self._peek().kind == "end":
            raise self._error("empty license expression", self._peek())
        node = self._expression()
        tok = self._peek()
        if tok.kind == "end":
            return node
        if tok.kind == "rparen":
            raise self._error("unbalanced ')'", tok)
        if tok.kind == "id":
            raise UnknownOperatorError(
                f"unknown operator {tok.text!r} at position {tok.pos} in {self._text!r}"
            )
        raise self._error("unexpected token", tok)

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek().kind == "op" and self._peek().text == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._primary()
        while self._peek().kind == "op" and self._peek().text == "AND":
            self._advance()
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        tok = self._peek()
        if tok.kind == "lparen":
            self._advance()
            node = self._expression()
            close = self._peek()
            if close.kind != "rparen":
                raise self._error("missing ')'", close)
            self._advance()
            return node
        if tok.kind == "id":
            self._advance()
            exception = None
            nxt = self._peek()
            if nxt.kind == "op" and nxt.text == "WITH":
                self._advance()
                exc = self._peek()
                if exc.kind != "id":
                    raise self._error("expected exception id after WITH", exc)
                self._advance()
                exception = exc.text
            return License(tok.text, exception)
        raise self._error("expected license id or '('", tok)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises SPDXSyntaxError for malformed input and UnknownOperatorError for
    unrecognised operator words.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


# ---------------------------------------------------------------- policy


def _norm(ids: Iterable[str] | None) -> frozenset[str]:
    return frozenset(str(i).strip().upper() for i in (ids or ()) if str(i).strip())


@dataclass(frozen=True)
class LicensePolicy:
    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm(self.allowed))
        object.__setattr__(self, "denied", _norm(self.denied))
        object.__setattr__(self, "review", _norm(self.review))

    def classify(self, identifier: str) -> tuple[Decision, str] | None:
        """Decision for one id from the lists, or None if no list names it."""
        key = identifier.upper()
        if key in self.denied:
            return Decision.DENY, f"{identifier} is on the denylist"
        if key in self.review:
            return Decision.REVIEW, f"{identifier} is on the copyleft review list"
        if key in self.allowed:
            return Decision.ALLOW, f"{identifier} is on the allowlist"
        return None

    def decide_license(self, lic: License) -> tuple[Decision, str]:
        if lic.exception is not None:
            whole = f"{lic.license_id} WITH {lic.exception}"
            hit = self.classify(whole)
            if hit is not None:
                return hit
        hit = self.classify(lic.license_id)
        if hit is not None:
            return hit
        return Decision.DENY, f"{lic.license_id} is on no policy list (unknown license)"


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[Decision, str]:
    if isinstance(node, License):
        return policy.decide_license(node)
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if isinstance(node, Or):
        # best of the two parts
        return left if left[0] <= right[0] else right
    # And: worst of the two parts
    return left if left[0] >= right[0] else right


def evaluate_expression(text: str, policy: LicensePolicy) -> tuple[Decision, str]:
    """Parse and decide one expression. Raises SPDXSyntaxError if malformed."""
    return _evaluate(parse_expression(text), policy)


# ---------------------------------------------------------------- inventory


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: Decision
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (no deny, no review)."""
        return all(d.passed for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.REVIEW)


def _coerce(item: Component | Mapping[str, Any]) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(name=str(item.get("name", "")), license=item.get("license"))
    raise TypeError(f"unsupported component type: {type(item).__name__}")


def evaluate_component(component: Component | Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component. Missing or malformed licenses are denied, never raised."""
    comp = _coerce(component)
    if comp.license is None or not str(comp.license).strip():
        return ComponentDecision(comp.name, comp.license, Decision.DENY, "missing license")
    try:
        decision, reason = evaluate_expression(str(comp.license), policy)
    except SPDXSyntaxError as exc:
        return ComponentDecision(comp.name, comp.license, Decision.DENY, f"malformed license: {exc}")
    return ComponentDecision(comp.name, comp.license, decision, reason)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, Any]], policy: LicensePolicy
) -> GateReport:
    """Judge every component independently; one bad entry does not stop the others."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

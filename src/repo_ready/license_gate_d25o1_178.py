"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive and must be upper case.  Anything else -- an
unknown operator such as ``XOR`` or ``and``, a stray character, unbalanced
parentheses, a dangling operator -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term is decided on its own (``deny`` beats ``review`` beats
``allow``; terms on no list are denied, so the gate fails closed), then ``AND``
takes the strictest decision of its operands and ``OR`` the most lenient one.
A term with an exception, such as ``GPL-2.0-only WITH Classpath-exception-2.0``,
is matched as a whole first and falls back to its license identifier.  A
component whose expression does not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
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
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_MAX_DEPTH = 64
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?))"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    end = len(text.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            bad = text[pos:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {bad!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr(0)
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._text!r}")
        self._pos += 1
        return token

    def _or_expr(self, depth: int) -> Node:
        operands = [self._and_expr(depth)]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr(depth))
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self, depth: int) -> Node:
        operands = [self._primary(depth)]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self, depth: int) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            if depth >= _MAX_DEPTH:
                raise LicenseExpressionError(f"parentheses nested deeper than {_MAX_DEPTH}")
            node = self._or_expr(depth + 1)
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"unbalanced '(' in {self._text!r}")
            return node
        license_id = self._identifier(token, "a license")
        if self._peek() != "WITH":
            return License(license_id)
        self._pos += 1
        exception = self._identifier(self._next("an exception"), "an exception")
        return License(license_id, exception)

    def _identifier(self, token: str, expected: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _combine(node: Node, decide: Callable[[License], str]) -> str:
    if isinstance(node, License):
        return decide(node)
    decisions = [_combine(operand, decide) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    return pick(decisions, key=_RANK.__getitem__)


def satisfies(expression: str, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be met using only *accepted* licenses."""
    policy = LicensePolicy(allowlist=frozenset(accepted))
    return evaluate_expression(expression, policy) == ALLOW


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def decide(self, term: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        for key in dict.fromkeys((str(term), term.license_id)):
            folded = key.casefold()
            for decision, listed, label in (
                (DENY, self.denylist, "denylist"),
                (REVIEW, self.copyleft_review, "copyleft-review list"),
                (ALLOW, self.allowlist, "allowlist"),
            ):
                if folded in {item.casefold() for item in listed}:
                    return decision, f"{term}: on {label}"
        return DENY, f"{term}: not on allowlist"


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return the policy decision for *expression*; raises on malformed input."""
    return _combine(parse_expression(expression), lambda term: policy.decide(term)[0])


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)
        return {ALLOW: "pass", REVIEW: "review", DENY: "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        tree = parse_expression(component.license)
    except LicenseExpressionError as exc:
        return ComponentDecision(component, DENY, (f"malformed license expression: {exc}",))
    reasons: list[str] = []

    def decide(term: License) -> str:
        decision, reason = policy.decide(term)
        reasons.append(reason)
        return decision

    return ComponentDecision(component, _combine(tree, decide), tuple(reasons))


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against *policy*."""
    return GateReport(tuple(_decide_component(c, policy) for c in components))

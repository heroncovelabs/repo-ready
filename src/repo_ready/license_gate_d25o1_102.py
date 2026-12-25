"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree of :class:`License`, :class:`And` and :class:`Or`
nodes using a recursive-descent parser for the grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators must be upper case.  Anything else -- an empty expression, a
dangling operator, unbalanced parentheses, an unknown operator such as
``XOR`` or ``&&`` -- raises :class:`LicenseExpressionError`; the parser never
guesses.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  Each license term is classified as ``deny``
(denylisted or not on the allowlist), ``review`` (copyleft that needs a human
review) or ``allow``.  An ``AND`` needs every operand to be acceptable, an
``OR`` takes the best operand.  Components whose expression does not parse are
denied, so the gate fails closed.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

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
    "decide_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<bad>\S))")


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

    def evaluate(self, accepts: Callable[[License], bool]) -> bool:
        return accepts(self)

    def alternatives(self) -> tuple[tuple[License, ...], ...]:
        return ((self,),)


@dataclass(frozen=True)
class And:
    """All operands apply at once."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(f"({op})" if isinstance(op, Or) else str(op) for op in self.operands)

    def evaluate(self, accepts: Callable[[License], bool]) -> bool:
        return all(op.evaluate(accepts) for op in self.operands)

    def alternatives(self) -> tuple[tuple[License, ...], ...]:
        combos = itertools.product(*(op.alternatives() for op in self.operands))
        return tuple(tuple(dict.fromkeys(itertools.chain.from_iterable(combo))) for combo in combos)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(op) for op in self.operands)

    def evaluate(self, accepts: Callable[[License], bool]) -> bool:
        return any(op.evaluate(accepts) for op in self.operands)

    def alternatives(self) -> tuple[tuple[License, ...], ...]:
        return tuple(alt for op in self.operands for alt in op.alternatives())


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}")
        token = match.group("paren") or match.group("word")
        if token:
            tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expr = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expr

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token == "(":
            expr = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier, not a parenthesized expression")
            return expr
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._pos += 1
        exception = self._identifier(self._next("an exception identifier"), "exception identifier")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"exception identifier {exception!r} cannot end with '+'")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(name.strip().casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists, matched case-insensitively.

    An entry may be a bare identifier (``GPL-2.0-only``) or a full term with
    an exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the full
    term takes precedence.  When both match, the denylist wins over
    copyleft review, which wins over the allowlist.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        keys = [str(term)]
        if term.exception is not None:
            keys.append(term.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return DENY, f"{key} is denylisted"
            if folded in self.copyleft_review:
                return REVIEW, f"{key} requires copyleft review"
            if folded in self.allowlist:
                return ALLOW, f"{key} is allowlisted"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str
    #: License terms of the chosen alternative, empty if the expression is invalid.
    selected: tuple[str, ...] = ()


def decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component, choosing the most permissive ``OR`` alternative."""
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as exc:
        return ComponentDecision(component, DENY, f"invalid license expression: {exc}")

    best: tuple[str, list[tuple[str, str]], tuple[License, ...]] | None = None
    for terms in expression.alternatives():
        results = [policy.classify(term) for term in terms]
        worst = max((decision for decision, _ in results), key=_RANK.__getitem__)
        if best is None or _RANK[worst] < _RANK[best[0]]:
            best = (worst, results, terms)

    assert best is not None
    decision, results, terms = best
    reason = "; ".join(reason for term_decision, reason in results if term_decision == decision)
    return ComponentDecision(component, decision, reason, tuple(str(term) for term in terms))


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, in inventory order."""
    return GateReport(tuple(decide_component(component, policy) for component in components))

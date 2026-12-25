"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tighter than ``AND``, which
binds tighter than ``OR``, and parentheses group.  Operators are matched
case-sensitively; anything else in operator position (``XOR``, ``and``,
``&&``, ...), unbalanced parentheses, dangling operators or a ``WITH`` that is
not followed by an exception id raise :class:`LicenseExpressionError`.

:func:`evaluate` answers whether an expression can be satisfied using only a
set of accepted licenses.  :func:`evaluate_inventory` gates a component
inventory against a :class:`LicensePolicy`: every license term is classified
as ``allow``, ``review`` or ``deny`` and the terms are combined with ``OR``
picking the least restrictive and ``AND`` the most restrictive decision.
The gate fails closed: a term that is on no list, a missing license and a
malformed expression all yield ``deny``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

DECISIONS = (ALLOW, REVIEW, DENY)
"""Per-component decisions, ordered from least to most restrictive."""

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """Two sub-expressions joined by ``AND`` or ``OR``."""

    operator: str
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} {self.operator} {self.right})"


Node = License | Compound


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(expression):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    """Recursive-descent parser over the SPDX expression grammar.

    ``or_expr   := and_expr ("OR" and_expr)*``
    ``and_expr  := with_expr ("AND" with_expr)*``
    ``with_expr := license-id ["WITH" exception-id] | "(" or_expr ")"``
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._pos += 1
            node = Compound("OR", node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._pos += 1
            node = Compound("AND", node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._pos += 1
        exception = self._identifier(self._next("an exception id"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} id, found {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(expression)).parse()


def _combine(node: Node, decide: Callable[[License], str]) -> str:
    if isinstance(node, License):
        return decide(node)
    left = _combine(node.left, decide)
    right = _combine(node.right, decide)
    pick = min if node.operator == "OR" else max
    return pick(left, right, key=_RANK.__getitem__)


def _keys(term: License) -> tuple[str, ...]:
    """Case-insensitive lookup keys, most specific first."""
    base = term.identifier.casefold()
    if term.exception is None:
        return (base,)
    return (str(term).casefold(), base)


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(item.split()).casefold() for item in identifiers)


def evaluate(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` licenses.

    A ``WITH`` term is accepted when either the full ``"id WITH exception"``
    form or its bare license id is accepted.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    allowed = _normalize(accepted)

    def decide(term: License) -> str:
        return ALLOW if any(key in allowed for key in _keys(term)) else DENY

    return _combine(node, decide) == ALLOW


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review license lists.

    Entries are license ids or full ``"id WITH exception"`` terms and match
    case-insensitively.  For each term the most specific entry wins; at the
    same specificity the denylist beats copyleft review, which beats the
    allowlist.  Terms on no list are denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft"):
            object.__setattr__(self, field, _normalize(getattr(self, field)))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in _keys(term):
            if key in self.deny:
                return DENY, f"{term}: denylisted"
            if key in self.copyleft:
                return REVIEW, f"{term}: copyleft, needs review"
            if key in self.allow:
                return ALLOW, f"{term}: allowlisted"
        return DENY, f"{term}: not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate outcome for a single inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The most restrictive component decision (``allow`` when empty)."""
        return max((c.decision for c in self.components), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component given as a mapping with ``name``, ``version``, ``license``."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("missing license expression",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, (f"malformed expression: {error}",))

    reasons: list[str] = []

    def decide(term: License) -> str:
        decision, reason = policy.classify(term)
        reasons.append(reason)
        return decision

    decision = _combine(node, decide)
    return ComponentDecision(name, version, expression, decision, tuple(reasons))


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Gate every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))

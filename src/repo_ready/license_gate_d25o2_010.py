"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tighter than ``AND``, which
binds tighter than ``OR``, and parentheses group.  Operators are
case-sensitive; anything that is not a well-formed expression -- a lowercase
or unknown operator such as ``and`` or ``&``, two licenses without an
operator between them, unbalanced parentheses, a dangling operator -- raises
:class:`LicenseExpressionError` instead of being guessed at.

:func:`satisfies` answers whether an expression can be honoured using only a
set of accepted licenses.  :func:`evaluate_inventory` gates a component
inventory against a :class:`LicensePolicy`: every license term is ``allow``
(allowlisted), ``review`` (copyleft that needs legal review) or ``deny``
(denylisted, or not on any list).  ``OR`` lets the consumer pick the best
option and ``AND`` imposes the worst one.  Gating is fail-closed: unknown
licenses and malformed expressions are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)|(?P<bad>\S))")
_IDENT_RE = re.compile(r"(?:(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9.\-]+\+?)")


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
class And:
    left: Node
    right: Node


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(expression):
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r} in {expression!r}")
        token = match.group("paren") or match.group("word")
        if token is not None:
            tokens.append(token)
    return tokens


class _Parser:
    """Recursive-descent parser over the token list of one expression."""

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._expression!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._expression!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._expression!r}")
        self._pos += 1
        return token

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() == "OR":
            self._pos += 1
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._peek() == "AND":
            self._pos += 1
            node = And(node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._peek() == "WITH":
            self._pos += 1
            if not isinstance(node, License) or node.exception is not None:
                raise LicenseExpressionError(f"WITH must follow a single license in {self._expression!r}")
            node = License(node.identifier, self._identifier("license exception"))
        return node

    def _parse_primary(self) -> Node:
        if self._peek() == "(":
            self._pos += 1
            node = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')' in {self._expression!r}")
            return node
        return License(self._identifier("license identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or not _IDENT_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {expected}, got {token!r} in {self._expression!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def _key(value: str) -> str:
    return value.casefold()


def satisfies(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be honoured using only *accepted* licenses.

    Entries of *accepted* are license identifiers or ``"<id> WITH <exception>"``
    terms; identifiers match case-insensitively.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {_key(" ".join(item.split())) for item in accepted}

    def walk(current: Node) -> bool:
        if isinstance(current, License):
            return _key(str(current)) in keys or (current.exception is None and _key(current.identifier) in keys)
        if isinstance(current, And):
            return walk(current.left) and walk(current.right)
        return walk(current.left) or walk(current.right)

    return walk(node)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license terms.

    Entries are license identifiers or ``"<id> WITH <exception>"`` terms.  A
    term listed with its exception takes precedence over its bare identifier,
    and the denylist wins over the other lists.  Terms on no list are denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            normalized = frozenset(_key(" ".join(item.split())) for item in getattr(self, name))
            object.__setattr__(self, name, normalized)

    def decide(self, term: License) -> tuple[str, str]:
        """Return the ``(verdict, reason)`` for a single license term."""
        candidates = [_key(str(term))]
        if term.exception is not None:
            candidates.append(_key(term.identifier))
        for candidate in candidates:
            if candidate in self.deny:
                return DENY, f"{term} is denylisted"
            if candidate in self.copyleft_review:
                return REVIEW, f"{term} is copyleft and needs review"
            if candidate in self.allow:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not on any policy list"


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The gate verdict for one component and the licenses it was judged on."""

    component: Component
    verdict: str
    licenses: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True when every component is allowed outright."""
        return all(decision.verdict == ALLOW for decision in self.decisions)

    @property
    def status(self) -> str:
        """The worst verdict across all components (``allow`` when empty)."""
        return max((d.verdict for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)


def _judge(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    if isinstance(node, License):
        verdict, reason = policy.decide(node)
        return verdict, (str(node),), (reason,)
    left = _judge(node.left, policy)
    right = _judge(node.right, policy)
    if isinstance(node, Or):
        return min(left, right, key=lambda result: _RANK[result[0]])
    verdict = max(left[0], right[0], key=_RANK.__getitem__)
    return verdict, left[1] + right[1], left[2] + right[2]


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied (fail-closed)."""
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, (), (f"malformed license expression: {error}",))
    verdict, licenses, reasons = _judge(node, policy)
    return ComponentDecision(component, verdict, licenses, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Gate every component of an inventory against *policy*."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))

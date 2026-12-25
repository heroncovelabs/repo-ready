"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

Operators must be written in upper case, as SPDX requires.  Anything that is
not a well-formed expression -- unbalanced parentheses, a dangling operator,
an unknown operator such as ``XOR``, ``and`` or ``/`` -- raises
:class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate` answers whether an expression can be satisfied using only a
set of accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to a
component inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is ``deny``
when denylisted or not listed at all (fail-closed), ``review`` when on the
copyleft-review list, and ``allow`` when allowlisted.  ``OR`` picks the most
permissive option and ``AND`` the most restrictive one.  License identifiers
match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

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

#: Per-component decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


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
    """Both operands must be complied with."""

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


Node = License | And | Or


class _Parser:
    """Recursive-descent parser over the token list of one expression."""

    def __init__(self, expression: str) -> None:
        self._tokens: list[str] = _TOKEN_RE.findall(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._next("license or '('")
        if token == "(":
            node = self._expression()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() == "WITH":
            self._index += 1
            exception = self._identifier(self._next("exception identifier"), "exception identifier")
            return License(identifier, exception)
        return License(identifier)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")") or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(expression).parse()


def evaluate(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    An accepted entry is either a bare identifier or ``"<id> WITH <exception>"``;
    a bare identifier also accepts that license with any exception.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {_normalize(entry) for entry in accepted}

    def satisfied(current: Node) -> bool:
        if isinstance(current, And):
            return satisfied(current.left) and satisfied(current.right)
        if isinstance(current, Or):
            return satisfied(current.left) or satisfied(current.right)
        return _normalize(str(current)) in keys or current.identifier.casefold() in keys

    return satisfied(node)


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license identifiers.

    Entries may be bare identifiers or ``"<id> WITH <exception>"``; an exact
    ``WITH`` entry takes precedence over the bare identifier.  When a term is
    on several lists the denylist wins over review, and review over allow.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(
            allow=frozenset(_normalize(entry) for entry in allow),
            deny=frozenset(_normalize(entry) for entry in deny),
            copyleft_review=frozenset(_normalize(entry) for entry in copyleft_review),
        )

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license term."""
        for key in (_normalize(str(term)), term.identifier.casefold()):
            if key in self.deny:
                return "deny", f"{term}: denylisted"
            if key in self.copyleft_review:
                return "review", f"{term}: copyleft review required"
            if key in self.allow:
                return "allow", f"{term}: allowlisted"
        return "deny", f"{term}: not in allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``"fail"`` if any component is denied, else ``"review"`` if any needs review, else ``"pass"``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(node: Node, policy: LicensePolicy) -> tuple[int, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return DECISIONS.index(decision), (reason,)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    if isinstance(node, Or):
        return min(left, right, key=lambda outcome: outcome[0])
    return max(left[0], right[0]), left[1] + right[1]


def evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied (fail-closed)."""
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, str(expression), "deny", (f"invalid license expression: {error}",))
    rank, reasons = _decide(node, policy)
    return ComponentDecision(name, expression, DECISIONS[rank], reasons)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to components given as ``{"name": ..., "license": ...}`` mappings."""
    return GateReport(
        tuple(
            evaluate_component(str(component.get("name", "<unnamed>")), component.get("license", ""), policy)
            for component in components
        )
    )

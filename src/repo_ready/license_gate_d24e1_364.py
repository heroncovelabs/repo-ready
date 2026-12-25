"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license ( "WITH" exception )? | "(" expression ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators must be written in upper case; anything else that looks like an
operator (``and``, ``XOR``, ``&``, ``/``, ``,`` ...), unbalanced parentheses,
dangling operators or adjacent identifiers raise
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Each license term is decided as follows, first match
wins (identifiers compare case-insensitively, and a ``WITH`` term is looked up
by its full ``"<license> WITH <exception>"`` form before its bare license):

- on the denylist: ``deny``;
- on the copyleft-review list: ``review``;
- on the allowlist: ``allow``;
- otherwise: ``deny`` (fail-closed).

``OR`` lets the consumer pick the best option and ``AND`` imposes the worst
one, ordered ``allow < review < deny``.  A component with a missing or
malformed license expression is denied.  The gate passes only when every
component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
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

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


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
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = License | And | Or


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:  # pragma: no cover - the pattern matches any non-space
            raise LicenseExpressionError(f"unexpected input at offset {position}")
        token = match.group("paren") or match.group("word")
        if token not in ("(", ")") and token not in _OPERATORS:
            if token.upper() in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
                raise LicenseExpressionError(f"unknown operator or token {token!r}")
        tokens.append(token)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._with_expression()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expression())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expression(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if token in _OPERATORS or token == ")":
            raise LicenseExpressionError(f"expected a license, got {token!r}")
        if self._peek() != "WITH":
            return License(token)
        self._index += 1
        exception = self._next("an exception identifier")
        if exception in _OPERATORS or exception in ("(", ")"):
            raise LicenseExpressionError(
                f"expected an exception identifier, got {exception!r}"
            )
        return License(token, exception)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers that are allowed, denied or need copyleft review."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, field, _normalize(getattr(self, field)))

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(license_).casefold()]
        if license_.exception is not None:
            keys.append(license_.identifier.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{license_} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{license_} requires copyleft review"
            if key in self.allowlist:
                return ALLOW, f"{license_} is allowlisted"
        return DENY, f"{license_} is not on the allowlist"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, License):
        return policy.decide(node)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _SEVERITY[result[0]])
    return max(results, key=lambda result: _SEVERITY[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate result."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "no license declared")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, f"invalid license expression: {error}"
        )
    decision, reason = evaluate_expression(node, policy)
    return ComponentDecision(name, version, str(node), decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name", "version", "license"}`` component under ``policy``."""
    return GateReport(
        tuple(_decide_component(component, policy) for component in components)
    )

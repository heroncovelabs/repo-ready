"""SPDX license expression evaluator and dependency license policy gate.

``parse_expression`` is a recursive-descent parser for SPDX expressions with
``AND``, ``OR``, ``WITH`` and nested parentheses (``AND`` binds tighter than
``OR``; ``WITH`` binds tightest).  Anything malformed raises
:class:`LicenseExpressionError` (fail-closed).

``evaluate_component`` / ``evaluate_inventory`` apply a :class:`LicensePolicy`
(allowlist, denylist, copyleft-review list).  Each leaf gets one of the
decisions ``allow``, ``review``, ``unknown`` or ``deny``; ``AND`` takes the
worst child, ``OR`` the best child.  Only ``allow`` passes the gate.
Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "UNKNOWN",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
UNKNOWN = "unknown"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, UNKNOWN: 2, DENY: 3}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?)|(\S))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def __str__(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            break
        if m.group(4) is not None:
            raise LicenseExpressionError(f"unexpected character {m.group(4)!r}")
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.pos += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.next()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.primary()
        while self.peek() == "AND":
            self.next()
            node = And(node, self.primary())
        return node

    def primary(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")" or tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        exception = None
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc.upper() in _OPERATORS or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            exception = exc
        nxt = self.peek()
        if nxt is not None and nxt not in ("AND", "OR", ")"):
            raise LicenseExpressionError(f"unknown operator or token {nxt!r}")
        return License(tok, exception)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST."""
    return _Parser(_tokenize(text)).parse()


def _norm(name: str) -> str:
    return name.strip().lower()


def _base(name: str) -> str:
    n = _norm(name)
    return n[:-1] if n.endswith("+") else n


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
        allowed_exceptions: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            frozenset(_norm(x) for x in allow),
            frozenset(_norm(x) for x in deny),
            frozenset(_norm(x) for x in copyleft_review),
            frozenset(_norm(x) for x in allowed_exceptions),
        )

    def classify(self, lic: License) -> str:
        keys = {_norm(lic.id), _base(lic.id)}
        if keys & self.deny:
            return DENY
        if keys & self.copyleft_review:
            # An explicitly allowed exception (e.g. Classpath) clears review.
            if lic.exception is not None and _norm(lic.exception) in self.allowed_exceptions:
                return ALLOW
            return REVIEW
        if keys & self.allow:
            return ALLOW
        return UNKNOWN


def _decide(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, License):
        return policy.classify(node)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    pick = max if isinstance(node, And) else min
    return pick(left, right, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return ``allow``/``review``/``unknown``/``deny`` for an expression."""
    return _decide(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    decision: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


_REASONS = {
    ALLOW: "all license terms satisfy the allowlist",
    REVIEW: "copyleft license requires manual review",
    UNKNOWN: "license is not on the allowlist",
    DENY: "license is denied by policy",
}


def evaluate_component(name: str, expression: str | None, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one component; invalid or missing expressions are denied."""
    if expression is None or not str(expression).strip():
        return ComponentDecision(name, expression, DENY, "missing license expression")
    try:
        decision = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, expression, DENY, f"invalid license expression: {exc}")
    return ComponentDecision(name, expression, decision, _REASONS[decision])


def evaluate_inventory(
    components: Mapping[str, str | None] | Iterable[tuple[str, str | None]],
    policy: LicensePolicy,
) -> GateReport:
    """Evaluate a ``name -> expression`` inventory in sorted name order."""
    items = components.items() if isinstance(components, Mapping) else components
    return GateReport(
        tuple(evaluate_component(n, e, policy) for n, e in sorted(items, key=lambda kv: kv[0]))
    )

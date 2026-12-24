"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseExpressionError",
    "License",
    "And",
    "Or",
    "parse_expression",
    "evaluate_policy",
    "ComponentDecision",
    "GateResult",
    "evaluate_inventory",
]


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or invalid gate input."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    @property
    def text(self) -> str:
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

_TOKEN = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?|LicenseRef-[A-Za-z0-9.\-]+))")
_OPERATORS = ("AND", "OR", "WITH")


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at position {pos}: {text[pos:pos + 1]!r}")
        tokens.append(m.group(0).strip())
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self) -> Node:
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.primary()
        while self.peek() == "AND":
            self.take()
            node = And(node, self.primary())
        return node

    def primary(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        if tok == "(":
            self.take()
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.take()
            return node
        if tok == ")" or tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        self.take()
        if self.peek() == "WITH":
            self.take()
            exc = self.peek()
            if exc is None or exc in ("(", ")") or exc in _OPERATORS:
                raise LicenseExpressionError("WITH requires an exception identifier")
            self.take()
            return License(tok, exc)
        return License(tok)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression (AND binds tighter than OR)."""
    return _Parser(_tokenize(text)).parse()


def _leaves(node: Node) -> Iterable[License]:
    if isinstance(node, License):
        yield node
    else:
        yield from _leaves(node.left)
        yield from _leaves(node.right)


def evaluate_policy(node: Node, leaf_ok) -> bool:
    """Evaluate node: AND needs both sides, OR needs either; leaf_ok(License)->bool."""
    if isinstance(node, License):
        return bool(leaf_ok(node))
    if isinstance(node, And):
        return evaluate_policy(node.left, leaf_ok) and evaluate_policy(node.right, leaf_ok)
    return evaluate_policy(node.left, leaf_ok) or evaluate_policy(node.right, leaf_ok)


def _unavoidable(node: Node, leaf_hit) -> bool:
    """True if every way of satisfying the expression includes a hit leaf."""
    if isinstance(node, License):
        return bool(leaf_hit(node))
    if isinstance(node, And):
        return _unavoidable(node.left, leaf_hit) or _unavoidable(node.right, leaf_hit)
    return _unavoidable(node.left, leaf_hit) and _unavoidable(node.right, leaf_hit)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str  # allowed | denied | review | not_allowed | invalid
    reason: str


@dataclass(frozen=True)
class GateResult:
    passed: bool
    decisions: list[ComponentDecision] = field(default_factory=list)


def _norm(items: Iterable[str]) -> frozenset[str]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise LicenseExpressionError("policy list must be a collection of license ids, not a string")
    out = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise LicenseExpressionError("policy entries must be non-empty strings")
        try:
            node = parse_expression(item)
        except LicenseExpressionError as exc:
            raise LicenseExpressionError(f"invalid policy entry {item!r}: {exc}") from exc
        if not isinstance(node, License):
            raise LicenseExpressionError(f"policy entry must be a single license id: {item!r}")
        out.add(node.text.lower())
    return frozenset(out)


def _matches(lic: License, names: frozenset[str]) -> bool:
    return lic.text.lower() in names or lic.id.lower() in names


def evaluate_inventory(
    components: Sequence[Mapping[str, object]],
    allowlist: Iterable[str] = (),
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = (),
) -> GateResult:
    """Decide each component. Precedence: denied > review > allowed > not_allowed.

    A component passes only when it is "allowed". Invalid expressions fail closed.
    """
    allow, deny, review = _norm(allowlist), _norm(denylist), _norm(copyleft)
    decisions: list[ComponentDecision] = []
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        expr = comp.get("license")
        expr_text = expr if isinstance(expr, str) else ""
        try:
            tree = parse_expression(expr)  # type: ignore[arg-type]
        except LicenseExpressionError as exc:
            decisions.append(ComponentDecision(name, version, expr_text, "invalid", str(exc)))
            continue
        if _unavoidable(tree, lambda l: _matches(l, deny)):
            d, r = "denied", "every license choice includes a denylisted license"
        elif _unavoidable(tree, lambda l: _matches(l, review) and l.text.lower() not in allow):
            d, r = "review", "copyleft license requires review"
        elif evaluate_policy(tree, lambda l: _matches(l, allow) and not _matches(l, deny)):
            d, r = "allowed", "expression satisfied by allowlist"
        else:
            d, r = "not_allowed", "expression not satisfied by allowlist"
        decisions.append(ComponentDecision(name, version, expr_text, d, r))
    return GateResult(all(x.decision == "allowed" for x in decisions), decisions)

"""SPDX license expression evaluator and dependency license policy gate."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseExpressionError",
    "parse_expression",
    "evaluate_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "evaluate_components",
]


class LicenseExpressionError(ValueError):
    """Raised (fail-closed) for malformed expressions or unknown operators."""


_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|(\+)|([A-Za-z0-9][A-Za-z0-9.\-]*)|(\S))")
_OPERATORS = {"AND", "OR", "WITH"}


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            break
        pos = m.end()
        if m.group(5):
            raise LicenseExpressionError(f"unexpected character {m.group(5)!r}")
        tok = m.group(0).strip()
        if tok == "+":
            # "GPL-2.0+" or-later suffix attaches to the preceding identifier
            if tokens and tokens[-1] not in {"(", ")"} and tokens[-1] not in _OPERATORS \
                    and not tokens[-1].endswith("+"):
                tokens[-1] += "+"
                continue
            raise LicenseExpressionError("unexpected '+'")
        tokens.append(tok)
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


# AST nodes: ("id", name) | ("with", name, exception) | ("and", l, r) | ("or", l, r)
Node = tuple


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.t = list(tokens)
        self.i = 0

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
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
            self.next()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.term()
        while self.peek() == "AND":
            self.next()
            node = ("and", node, self.term())
        return node

    def term(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")" or tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator must be upper case: {tok!r}")
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc in {"(", ")"} or exc.upper() in _OPERATORS or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return ("with", tok, exc)
        return ("id", tok)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression into a nested-tuple AST (recursive descent)."""
    return _Parser(_tokenize(text)).parse()


def _leaf_key(node: Node) -> str:
    return node[1] if node[0] == "id" else f"{node[1]} WITH {node[2]}"


def _leaves(node: Node) -> list[Node]:
    if node[0] in ("id", "with"):
        return [node]
    return _leaves(node[1]) + _leaves(node[2])


def evaluate_expression(node_or_text, accepts) -> bool:
    """Evaluate an expression; ``accepts(leaf_key)`` says if a license is OK.

    AND needs both sides satisfied, OR needs either side.
    """
    node = parse_expression(node_or_text) if isinstance(node_or_text, str) else node_or_text
    kind = node[0]
    if kind in ("id", "with"):
        return bool(accepts(_leaf_key(node)))
    if kind == "and":
        return evaluate_expression(node[1], accepts) and evaluate_expression(node[2], accepts)
    if kind == "or":
        return evaluate_expression(node[1], accepts) or evaluate_expression(node[2], accepts)
    raise LicenseExpressionError(f"unknown node {kind!r}")


def _matches(leaf: str, patterns: frozenset[str]) -> bool:
    low = leaf.lower()
    if low in patterns:
        return True
    return low.split(" with ")[0] in patterns


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    @classmethod
    def create(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "LicensePolicy":
        def norm(xs: Iterable[str]) -> frozenset[str]:
            return frozenset(x.lower() for x in xs)

        return cls(norm(allow), norm(deny), norm(copyleft))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str
    decision: str  # "allow" | "deny" | "review"
    reason: str


@dataclass
class GateResult:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == "allow" for d in self.decisions)

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


def _decide(name: str, expr: str | None, policy: LicensePolicy) -> ComponentDecision:
    if not expr:
        return ComponentDecision(name, expr or "", "deny", "missing license")
    try:
        node = parse_expression(expr)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, expr, "deny", f"invalid expression: {exc}")
    clean = evaluate_expression(
        node,
        lambda k: _matches(k, policy.allow)
        and not _matches(k, policy.deny)
        and not _matches(k, policy.copyleft),
    )
    if clean:
        return ComponentDecision(name, expr, "allow", "satisfied by allowlist")
    reviewable = evaluate_expression(
        node,
        lambda k: not _matches(k, policy.deny)
        and (_matches(k, policy.allow) or _matches(k, policy.copyleft)),
    )
    if reviewable:
        return ComponentDecision(name, expr, "review", "requires copyleft review")
    denied = [_leaf_key(n) for n in _leaves(node) if _matches(_leaf_key(n), policy.deny)]
    if denied:
        return ComponentDecision(name, expr, "deny", "denied license: " + ", ".join(denied))
    return ComponentDecision(name, expr, "deny", "license not in allowlist")


def evaluate_components(components, policy: LicensePolicy) -> GateResult:
    """Decide each component.

    Accepts ``[{"name": ..., "license": ...}]`` or ``{name: license}``.
    """
    if isinstance(components, Mapping):
        items = list(components.items())
    else:
        items = [(c.get("name", ""), c.get("license")) for c in components]
    return GateResult([_decide(n, lic, policy) for n, lic in items])

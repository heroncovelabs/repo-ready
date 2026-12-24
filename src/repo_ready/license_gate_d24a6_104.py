"""SPDX license expression evaluator and dependency license policy gate.

Grammar (recursive descent, ``AND`` binds tighter than ``OR``)::

    expr     := and_expr ("OR" and_expr)*
    and_expr := term ("AND" term)*
    term     := "(" expr ")" | ID ["WITH" ID]

Malformed input raises :class:`LicenseExpressionError` (fail-closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

__all__ = [
    "LicenseExpressionError",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_components",
]

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions."""


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character at position {pos}: {text[pos:].strip()[:1]!r}"
            )
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    return tokens


# AST: ("id", name, exception|None) | ("and", [nodes]) | ("or", [nodes])
def parse_expression(text: str) -> tuple:
    tokens = _tokenize(text)
    idx = 0

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def is_op(tok: str | None, op: str) -> bool:
        return tok is not None and tok.upper() == op

    def take() -> str:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def expr() -> tuple:
        nodes = [and_expr()]
        while is_op(peek(), "OR"):
            take()
            nodes.append(and_expr())
        return nodes[0] if len(nodes) == 1 else ("or", nodes)

    def and_expr() -> tuple:
        nodes = [term()]
        while is_op(peek(), "AND"):
            take()
            nodes.append(term())
        return nodes[0] if len(nodes) == 1 else ("and", nodes)

    def term() -> tuple:
        tok = peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        if tok == "(":
            take()
            node = expr()
            if peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            take()
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        take()
        exc = None
        if is_op(peek(), "WITH"):
            take()
            e = peek()
            if e is None or e in ("(", ")") or e.upper() in _OPERATORS:
                raise LicenseExpressionError("WITH requires an exception identifier")
            exc = take()
        return ("id", tok, exc)

    node = expr()
    if idx != len(tokens):
        raise LicenseExpressionError(f"unexpected token {tokens[idx]!r}")
    return node


def _license_text(node: tuple) -> str:
    return node[1] if node[2] is None else f"{node[1]} WITH {node[2]}"


def evaluate_expression(text: str | tuple, is_allowed: Callable[[str], bool]) -> bool:
    """Evaluate an expression; ``is_allowed(leaf_text)`` decides each leaf."""
    node = parse_expression(text) if isinstance(text, str) else text

    def ev(n: tuple) -> bool:
        if n[0] == "id":
            return bool(is_allowed(_license_text(n)))
        if n[0] == "and":
            return all(ev(c) for c in n[1])
        if n[0] == "or":
            return any(ev(c) for c in n[1])
        raise LicenseExpressionError(f"unknown node {n[0]!r}")

    return ev(node)


def _leaves(node: tuple) -> list[tuple]:
    if node[0] == "id":
        return [node]
    return [leaf for c in node[1] for leaf in _leaves(c)]


def _norm(s: str) -> str:
    return s.strip().lower()


class LicensePolicy:
    """Allowlist / denylist / copyleft-review policy (case-insensitive)."""

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
        allowed_exceptions: Iterable[str] = (),
    ) -> None:
        self.allowlist = frozenset(_norm(v) for v in allowlist)
        self.denylist = frozenset(_norm(v) for v in denylist)
        self.copyleft_review = frozenset(_norm(v) for v in copyleft_review)
        # Exceptions (e.g. Classpath-exception-2.0) that neutralise copyleft review.
        self.allowed_exceptions = frozenset(_norm(v) for v in allowed_exceptions)

    def classify(self, node: tuple) -> str:
        """Return 'denied', 'review', 'allowed' or 'unknown' for a leaf."""
        lic = _norm(node[1])
        exc = _norm(node[2]) if node[2] else None
        full = _norm(_license_text(node))
        if full in self.denylist or lic in self.denylist:
            return "denied"
        if exc is not None and exc in self.allowed_exceptions:
            if lic in self.allowlist or lic in self.copyleft_review or full in self.allowlist:
                return "allowed"
        if lic in self.copyleft_review or full in self.copyleft_review:
            return "review"
        if lic in self.allowlist or full in self.allowlist:
            return "allowed"
        return "unknown"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: str  # "pass" | "fail" | "review"
    reason: str


@dataclass
class GateResult:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(d.decision == "pass" for d in self.decisions)

    @property
    def failed(self) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == "fail"]

    @property
    def review(self) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == "review"]


_ORDER = {"pass": 0, "review": 1, "fail": 2}


def _decide(expression: str, policy: LicensePolicy) -> tuple[str, str]:
    try:
        tree = parse_expression(expression)
    except LicenseExpressionError as exc:
        return "fail", f"invalid license expression: {exc}"

    def rank(n: tuple) -> str:
        if n[0] == "id":
            return {"allowed": "pass", "review": "review"}.get(policy.classify(n), "fail")
        vals = [rank(c) for c in n[1]]
        pick = min if n[0] == "or" else max
        return pick(vals, key=_ORDER.__getitem__)

    outcome = rank(tree)
    classes = {_license_text(n): policy.classify(n) for n in _leaves(tree)}
    if outcome == "pass":
        return "pass", "all licenses allowed"
    if outcome == "review":
        rev = sorted(k for k, v in classes.items() if v == "review")
        return "review", "copyleft review required: " + ", ".join(rev)
    denied = sorted(k for k, v in classes.items() if v == "denied")
    if denied:
        return "fail", "denied license: " + ", ".join(denied)
    unknown = sorted(k for k, v in classes.items() if v == "unknown")
    return "fail", "license not in allowlist: " + ", ".join(unknown)


def evaluate_components(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateResult:
    """Evaluate ``{"name": ..., "license": ...}`` components against a policy."""
    result = GateResult()
    for comp in components:
        name = str(comp.get("name", ""))
        lic = comp.get("license")
        if not isinstance(lic, str) or not lic.strip():
            result.decisions.append(ComponentDecision(name, None, "fail", "missing license"))
            continue
        decision, reason = _decide(lic, policy)
        result.decisions.append(ComponentDecision(name, lic, decision, reason))
    return result

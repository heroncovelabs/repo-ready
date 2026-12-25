"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "LicenseExpressionError",
    "License",
    "And",
    "Or",
    "parse_expression",
    "license_ids",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]


class LicenseExpressionError(ValueError):
    """Raised (fail-closed) for malformed SPDX expressions."""


@dataclass(frozen=True)
class License:
    id: str
    exception: Optional[str] = None
    or_later: bool = False

    def __str__(self) -> str:
        text = self.id + ("+" if self.or_later else "")
        return f"{text} WITH {self.exception}" if self.exception else text


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?)|(.))")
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
        if m.group(4) is not None:
            raise LicenseExpressionError(f"unexpected character {m.group(4)!r}")
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            if tok.upper() in _OPERATORS:
                raise LicenseExpressionError(f"misplaced operator {tok!r}")
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.atom()
        while self.peek() == "AND":
            self.take()
            node = And(node, self.atom())
        return node

    def atom(self) -> Node:
        tok = self.take()
        if tok == "(":
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.take()
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        or_later = tok.endswith("+")
        ident = tok[:-1] if or_later else tok
        if not ident:
            raise LicenseExpressionError("empty license identifier")
        exception = None
        if self.peek() == "WITH":
            self.take()
            exc = self.peek()
            if exc is None or exc in ("(", ")") or exc.upper() in _OPERATORS or exc.endswith("+"):
                raise LicenseExpressionError("WITH requires an exception identifier")
            self.take()
            exception = exc
        return License(ident, exception, or_later)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression (AND binds tighter than OR); fail closed."""
    return _Parser(_tokenize(text)).parse()


def license_ids(node: Node) -> list[str]:
    if isinstance(node, License):
        return [str(node)]
    return license_ids(node.left) + license_ids(node.right)


def _norm(s: str) -> str:
    return s.strip().lower()


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    copyleft_review: frozenset = frozenset()

    @classmethod
    def create(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            frozenset(_norm(x) for x in allow),
            frozenset(_norm(x) for x in deny),
            frozenset(_norm(x) for x in copyleft_review),
        )

    def classify(self, lic: License) -> str:
        """Return 'deny', 'review', 'allow' or 'unknown' for one license term."""
        keys = {_norm(str(lic)), _norm(lic.id + ("+" if lic.or_later else "")), _norm(lic.id)}
        if lic.exception:
            # an exception-qualified term must match exactly; never fall back to bare id allow
            keys = {_norm(str(lic))}
            if keys & self.deny:
                return "deny"
            if keys & self.allow:
                return "allow"
            bare = _norm(lic.id)
            if bare in self.deny:
                return "deny"
            if bare in self.copyleft_review or bare in self.allow:
                return "review" if bare in self.copyleft_review else "allow"
            return "unknown"
        if keys & self.deny:
            return "deny"
        if keys & self.copyleft_review:
            return "review"
        if keys & self.allow:
            return "allow"
        return "unknown"


_RANK = {"allow": 0, "review": 1, "unknown": 2, "deny": 3}


def evaluate_expression(node: Union[Node, str], policy: LicensePolicy) -> str:
    """Evaluate to 'allow', 'review', 'unknown' or 'deny'.

    AND takes the worst outcome of both sides; OR takes the best.
    """
    if isinstance(node, str):
        node = parse_expression(node)
    if isinstance(node, License):
        return policy.classify(node)
    a = evaluate_expression(node.left, policy)
    b = evaluate_expression(node.right, policy)
    pick = max if isinstance(node, And) else min
    return pick(a, b, key=_RANK.__getitem__)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str  # pass | review | fail
    reason: str
    licenses: tuple = field(default_factory=tuple)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple
    passed: bool

    @property
    def failed(self) -> list:
        return [d for d in self.decisions if d.decision == "fail"]

    @property
    def review(self) -> list:
        return [d for d in self.decisions if d.decision == "review"]


_OUTCOME = {
    "allow": ("pass", "allowed by policy"),
    "review": ("review", "copyleft license requires manual review"),
    "unknown": ("fail", "license not in allowlist"),
    "deny": ("fail", "license denied by policy"),
}


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unknown>"))
    version = str(component.get("version", ""))
    expr = component.get("license")
    if not isinstance(expr, str) or not expr.strip():
        return ComponentDecision(name, version, str(expr or ""), "fail", "missing license expression")
    try:
        node = parse_expression(expr)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, expr, "fail", f"invalid license expression: {exc}")
    outcome = evaluate_expression(node, policy)
    decision, reason = _OUTCOME[outcome]
    return ComponentDecision(name, version, expr, decision, reason, tuple(license_ids(node)))


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    decisions = tuple(evaluate_component(c, policy) for c in components)
    return GateReport(decisions, all(d.decision == "pass" for d in decisions))

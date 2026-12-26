"""SPDX license expression evaluator and dependency license policy gate.

``parse_expression`` turns an SPDX expression (``AND``, ``OR``, ``WITH``
exceptions and nested parentheses) into a small tree using a recursive-descent
parser.  ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Malformed input always raises :class:`LicenseExpressionError` (fail-closed);
nothing is guessed or silently repaired.

``evaluate_expression`` reduces a tree to ``allow``, ``review`` or ``deny``
under a :class:`LicensePolicy`: ``AND`` takes the worst branch, ``OR`` takes
the best.  ``evaluate_components`` applies that to a component inventory and
returns one :class:`ComponentDecision` per component.  Only the standard
library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

__all__ = [
    "ALLOW",
    "BinaryExpr",
    "ComponentDecision",
    "DENY",
    "GateResult",
    "LicenseExpressionError",
    "LicenseId",
    "LicensePolicy",
    "REVIEW",
    "WithExpr",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9][A-Za-z0-9.\-]*\+?")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseId:
    """A single license identifier, optionally with the ``+`` suffix."""

    name: str


@dataclass(frozen=True)
class WithExpr:
    """``license WITH exception``."""

    license: LicenseId
    exception: str


@dataclass(frozen=True)
class BinaryExpr:
    """``AND`` / ``OR`` node over two or more operands."""

    op: str
    operands: tuple


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos]!r} at {pos}"
            )
        tokens.append(m.group(0))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def _peek_op(self, op: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.upper() == op

    def parse(self):
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def _chain(self, op: str, sub):
        operands = [sub()]
        while self._peek_op(op):
            self.i += 1
            operands.append(sub())
        return operands[0] if len(operands) == 1 else BinaryExpr(op, tuple(operands))

    def or_expr(self):
        return self._chain("OR", self.and_expr)

    def and_expr(self):
        return self._chain("AND", self.with_expr)

    def with_expr(self):
        node = self.primary()
        if self._peek_op("WITH"):
            if not isinstance(node, LicenseId):
                raise LicenseExpressionError("WITH requires a license identifier")
            self.i += 1
            exc = self.next()
            if (
                exc in ("(", ")")
                or exc.upper() in _OPERATORS
                or exc.endswith("+")
            ):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            node = WithExpr(node, exc)
        return node

    def primary(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        return LicenseId(tok)


def parse_expression(text: str):
    """Parse ``text`` into a tree; raise :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


def _norm_set(items: Iterable[str]) -> frozenset:
    return frozenset(i.lower() for i in items)


class LicensePolicy:
    """Allow/deny/copyleft-review lists of SPDX identifiers (case-insensitive).

    The denylist wins over everything.  Copyleft licenses need review unless
    allowlisted or denied.  Anything else is denied (fail-closed).  An entry
    like ``"GPL-2.0-only WITH Classpath-exception-2.0"`` targets one specific
    exception pairing and takes precedence over the bare license entry.
    """

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        self.allow = _norm_set(allow)
        self.deny = _norm_set(deny)
        self.copyleft_review = _norm_set(copyleft_review)

    def _classify(self, key: str) -> str | None:
        if key in self.deny:
            return DENY
        if key in self.allow:
            return ALLOW
        if key in self.copyleft_review:
            return REVIEW
        return None

    def decide(self, node) -> str:
        base = node.license.name if isinstance(node, WithExpr) else node.name
        keys = [base.lower()]
        if isinstance(node, WithExpr):
            keys.insert(0, f"{base} WITH {node.exception}".lower())
        # A denied bare license stays denied even with an exception.
        if base.lower() in self.deny:
            return DENY
        for key in keys:
            verdict = self._classify(key)
            if verdict is not None:
                return verdict
        return DENY


def evaluate_expression(expr, policy: LicensePolicy) -> str:
    """Return ``allow``, ``review`` or ``deny`` for a parsed tree or string."""
    if isinstance(expr, str):
        expr = parse_expression(expr)
    if isinstance(expr, (LicenseId, WithExpr)):
        return policy.decide(expr)
    if isinstance(expr, BinaryExpr):
        results = [evaluate_expression(o, policy) for o in expr.operands]
        if expr.op == "AND":
            return max(results, key=_SEVERITY.__getitem__)
        if expr.op == "OR":
            return min(results, key=_SEVERITY.__getitem__)
    raise LicenseExpressionError(f"unknown expression node {expr!r}")


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple
    passed: bool

    @property
    def denied(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


_REASONS = {
    ALLOW: "license expression satisfies the policy",
    REVIEW: "copyleft license requires manual review",
    DENY: "license denied or not allowlisted",
}


def evaluate_components(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateResult:
    """Decide every component; the gate passes only if all are allowed.

    Each component is a mapping with ``name`` and ``license`` (optionally
    ``version``).  A missing or malformed license denies the component
    instead of raising.
    """
    decisions = []
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        lic = comp.get("license")
        if not isinstance(lic, str) or not lic.strip():
            decision, reason = DENY, "missing license expression"
            lic = "" if lic is None else str(lic)
        else:
            try:
                decision = evaluate_expression(parse_expression(lic), policy)
                reason = _REASONS[decision]
            except LicenseExpressionError as exc:
                decision, reason = DENY, f"invalid license expression: {exc}"
        decisions.append(ComponentDecision(name, version, lic, decision, reason))
    return GateResult(tuple(decisions), all(d.decision == ALLOW for d in decisions))

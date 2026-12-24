"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression into
an AST with a recursive-descent parser (``OR`` < ``AND`` < ``WITH``, with
parentheses).  Anything malformed -- unbalanced parentheses, dangling or
unknown operators, bad identifiers -- raises :class:`LicenseExpressionError`
(fail-closed).  :func:`evaluate_inventory` applies a :class:`LicensePolicy`
(allowlist, denylist, copyleft review list) to each component.

Decisions are ``allow``, ``review`` or ``deny``.  ``AND`` takes the worst
decision of its operands, ``OR`` the best (the consumer may pick).  A license
that is on no list needs review.  The gate passes only when every component is
allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\+?$")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or unknown operator."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    @property
    def key(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = Union[License, BinOp]


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected input at {pos}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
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
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.primary()
        while self.peek() == "AND":
            self.next()
            node = BinOp("AND", node, self.primary())
        return node

    def primary(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        ident = self.identifier(tok)
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc in _OPERATORS:
                raise LicenseExpressionError("expected exception identifier after WITH")
            if not _ID_RE.match(exc) or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return License(ident, exc)
        return License(ident)

    @staticmethod
    def identifier(tok: str) -> str:
        if tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        if not _ID_RE.match(tok):
            raise LicenseExpressionError(f"invalid license identifier {tok!r}")
        return tok


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression into an AST (fail-closed)."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True, init=False)
class LicensePolicy:
    allowlist: frozenset[str]
    denylist: frozenset[str]
    copyleft_review: frozenset[str]

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowlist", frozenset(allowlist))
        object.__setattr__(self, "denylist", frozenset(denylist))
        object.__setattr__(self, "copyleft_review", frozenset(copyleft_review))

    def decide_license(self, lic: License) -> str:
        keys = [lic.key] if lic.exception is None else [lic.key, lic.id]
        for key in keys:
            if key in self.denylist:
                return DENY
            if key in self.allowlist:
                return ALLOW
            if key in self.copyleft_review:
                return REVIEW
        return REVIEW


def evaluate_node(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, License):
        return policy.decide_license(node)
    left = evaluate_node(node.left, policy)
    right = evaluate_node(node.right, policy)
    pick = max if node.op == "AND" else min
    return pick(left, right, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    return evaluate_node(parse_expression(text), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: object
    decision: str
    reason: str


@dataclass
class GateReport:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == DENY]

    @property
    def needs_review(self) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == REVIEW]


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide each component ``{"name": ..., "license": <SPDX expression>}``.

    An unparseable or missing license is denied (fail-closed) with the parse
    error as the reason.
    """
    report = GateReport()
    for comp in components:
        name = str(comp.get("name", "<unnamed>"))
        lic = comp.get("license")
        try:
            decision = evaluate_expression(lic, policy)  # type: ignore[arg-type]
            reason = f"{lic!r} evaluates to {decision}"
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        report.decisions.append(ComponentDecision(name, lic, decision, reason))
    return report

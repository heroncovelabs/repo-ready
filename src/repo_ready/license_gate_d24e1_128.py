"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression into
a small AST using a recursive-descent parser (``OR`` binds loosest, then
``AND``, then ``WITH``; parentheses nest).  Anything malformed, including
unknown operators, raises :class:`LicenseExpressionError` (fail-closed).

:func:`evaluate_components` applies a :class:`Policy` to a component inventory
and returns one :class:`ComponentDecision` per component.  Decisions are
``allow``, ``review`` or ``deny``; ``OR`` picks the best alternative, ``AND``
the worst, and an unparseable or missing license is denied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

DEFAULT_COPYLEFT = frozenset(
    {
        "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
        "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later",
        "AGPL-3.0-only", "AGPL-3.0-or-later", "MPL-2.0", "EPL-1.0", "EPL-2.0",
        "CDDL-1.0", "CDDL-1.1", "EUPL-1.1", "EUPL-1.2", "SSPL-1.0",
    }
)

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally with a ``WITH`` exception."""

    id: str
    exception: Optional[str] = None

    def __str__(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BoolOp:
    """An ``AND`` / ``OR`` node over two or more operands."""

    op: str
    operands: tuple

    def __str__(self) -> str:
        return "(" + f" {self.op} ".join(str(o) for o in self.operands) + ")"


Node = Union[License, BoolOp]


def _tokenize(text: str) -> list:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at {pos}: {text[pos:pos + 1]!r}")
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> Optional[str]:
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def _chain(self, op: str, sub) -> Node:
        items = [sub()]
        while self.peek() == op:
            self.next()
            items.append(sub())
        return items[0] if len(items) == 1 else BoolOp(op, tuple(items))

    def or_expr(self) -> Node:
        return self._chain("OR", self.and_expr)

    def and_expr(self) -> Node:
        return self._chain("AND", self.with_expr)

    def with_expr(self) -> Node:
        node = self.primary()
        if self.peek() == "WITH":
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a license id")
            self.next()
            exc = self.next()
            if exc is None or exc in _OPERATORS or exc in ("(", ")"):
                raise LicenseExpressionError("WITH requires an exception id")
            node = License(node.id, exc)
        return node

    def primary(self) -> Node:
        tok = self.next()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        if tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        return License(tok)


def _is_id(tok: str) -> bool:
    return tok not in ("(", ")") and tok not in _OPERATORS


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression, raising :class:`LicenseExpressionError`."""
    tokens = _tokenize(text)
    # Two adjacent identifiers mean an unknown/missing operator (``MIT XOR ISC``).
    for a, b in zip(tokens, tokens[1:]):
        if _is_id(a) and _is_id(b):
            raise LicenseExpressionError(f"unknown operator or missing operator near {b!r}")
    return _Parser(tokens).parse()


@dataclass(frozen=True)
class Policy:
    """Allowlist, denylist and copyleft-review sets (case-insensitive ids)."""

    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    copyleft_review: frozenset = DEFAULT_COPYLEFT
    allowed_exceptions: frozenset = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, frozenset(s.lower() for s in getattr(self, name)))

    def classify(self, lic: License) -> tuple:
        key = lic.id.lower()
        if key in self.deny:
            return DENY, f"{lic.id} is denylisted"
        if key in self.allow:
            if lic.exception and lic.exception.lower() not in self.allowed_exceptions:
                return REVIEW, f"{lic.id} with unlisted exception {lic.exception}"
            return ALLOW, f"{lic.id} is allowlisted"
        if key in self.copyleft_review:
            return REVIEW, f"{lic.id} is copyleft and needs review"
        return DENY, f"{lic.id} is not on the allowlist"


def evaluate_expression(node: Node, policy: Policy) -> tuple:
    """Return ``(decision, reason)`` for a parsed expression."""
    if isinstance(node, License):
        return policy.classify(node)
    results = [evaluate_expression(o, policy) for o in node.operands]
    pick = min if node.op == "OR" else max
    return pick(results, key=lambda r: _RANK[r[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def evaluate_components(components: Iterable[Mapping[str, Any]], policy: Policy) -> GateReport:
    """Decide each component ``{name, version, license}``; fail-closed."""
    out = []
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        raw = comp.get("license")
        if not isinstance(raw, str) or not raw.strip():
            out.append(ComponentDecision(name, version, "", DENY, "missing license"))
            continue
        try:
            decision, reason = evaluate_expression(parse_expression(raw), policy)
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        out.append(ComponentDecision(name, version, raw, decision, reason))
    return GateReport(tuple(out))

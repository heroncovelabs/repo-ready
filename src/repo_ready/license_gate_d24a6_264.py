"""SPDX license expression evaluator and dependency license policy gate.

``parse_expression`` is a recursive-descent parser for SPDX expressions with
``WITH`` (binds tightest), ``AND`` and ``OR`` (loosest) plus nested
parentheses.  Anything malformed, including unknown operators, raises
:class:`LicenseSyntaxError` (fail-closed).

``evaluate_inventory`` checks components against a :class:`LicensePolicy`
(allowlist, denylist, copyleft-review list).  Each leaf license is classified
``allow`` < ``review`` < ``deny``; ``AND`` takes the worst outcome of its
operands and ``OR`` the best one.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "GateResult",
    "LicenseNode",
    "LicensePolicy",
    "LicenseSyntaxError",
    "OrNode",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<id>[A-Za-z0-9][A-Za-z0-9.\-:]*\+?))")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally with a ``WITH`` exception."""

    license_id: str
    exception: Optional[str] = None

    def __str__(self) -> str:
        if self.exception:
            return f"{self.license_id} WITH {self.exception}"
        return self.license_id


@dataclass(frozen=True)
class AndNode:
    operands: tuple

    def __str__(self) -> str:
        return "(" + " AND ".join(str(o) for o in self.operands) + ")"


@dataclass(frozen=True)
class OrNode:
    operands: tuple

    def __str__(self) -> str:
        return "(" + " OR ".join(str(o) for o in self.operands) + ")"


Node = Union[LicenseNode, AndNode, OrNode]


def _tokenize(text: str) -> list:
    if not isinstance(text, str):
        raise LicenseSyntaxError("expression must be a string")
    tokens = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseSyntaxError(
                f"unexpected character at offset {pos}: {text[pos:].lstrip()[:1]!r}"
            )
        tokens.append(m.group("paren") or m.group("id"))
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
            raise LicenseSyntaxError("empty expression")
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            if tok == ")":
                raise LicenseSyntaxError("unbalanced ')'")
            raise LicenseSyntaxError(f"unknown operator or unexpected token {tok!r}")
        return node

    def or_expr(self) -> Node:
        items = [self.and_expr()]
        while self.peek() == "OR":
            self.next()
            items.append(self.and_expr())
        return items[0] if len(items) == 1 else OrNode(tuple(items))

    def and_expr(self) -> Node:
        items = [self.with_expr()]
        while self.peek() == "AND":
            self.next()
            items.append(self.with_expr())
        return items[0] if len(items) == 1 else AndNode(tuple(items))

    def with_expr(self) -> Node:
        tok = self.next()
        if tok is None:
            raise LicenseSyntaxError("unexpected end of expression")
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseSyntaxError("missing ')'")
            if self.peek() == "WITH":
                raise LicenseSyntaxError("WITH must follow a license id")
            return node
        if tok == ")":
            raise LicenseSyntaxError("unexpected ')'")
        if tok.upper() in _OPERATORS:
            raise LicenseSyntaxError(f"operator {tok!r} where a license id was expected")
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc is None or exc in ("(", ")") or exc.upper() in _OPERATORS or exc.endswith("+"):
                raise LicenseSyntaxError("WITH requires an exception id")
            return LicenseNode(tok, exc)
        return LicenseNode(tok)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression into an AST or raise :class:`LicenseSyntaxError`."""
    return _Parser(_tokenize(text)).parse()


def _norm(value: str) -> str:
    return " ".join(value.strip().lower().split())


@dataclass(frozen=True)
class LicensePolicy:
    """Policy sets; ids are compared case-insensitively.

    ``allowlist`` of ``None`` means every license not denied is allowed; an
    explicit (even empty) allowlist denies unlisted licenses.  Entries may be
    ``"ID"`` or ``"ID WITH EXCEPTION"``.  ``review`` lists copyleft licenses
    needing manual review; ``waiving_exceptions`` are exceptions that remove
    that review requirement.
    """

    allowlist: Optional[frozenset] = None
    denylist: frozenset = frozenset()
    review: frozenset = frozenset()
    waiving_exceptions: frozenset = frozenset()

    def __post_init__(self) -> None:
        def norm_set(values: Iterable[str]) -> frozenset:
            return frozenset(_norm(v) for v in values)

        allow = None if self.allowlist is None else norm_set(self.allowlist)
        object.__setattr__(self, "allowlist", allow)
        object.__setattr__(self, "denylist", norm_set(self.denylist))
        object.__setattr__(self, "review", norm_set(self.review))
        object.__setattr__(self, "waiving_exceptions", norm_set(self.waiving_exceptions))


def _classify_leaf(node: LicenseNode, policy: LicensePolicy) -> tuple:
    lic = _norm(node.license_id)
    base = lic[:-1] if lic.endswith("+") else lic
    full = f"{lic} with {_norm(node.exception)}" if node.exception else lic
    names = {lic, base, full}
    if names & policy.denylist:
        return DENY, f"{node} is denylisted"
    if node.exception and full in (policy.allowlist or ()):
        return ALLOW, f"{node} is allowlisted"
    if node.exception and _norm(node.exception) in policy.waiving_exceptions:
        review = False
    else:
        review = bool(names & policy.review)
    if policy.allowlist is not None and not (names & policy.allowlist):
        return DENY, f"{node} is not in the allowlist"
    if review:
        return REVIEW, f"{node} requires copyleft review"
    return ALLOW, f"{node} is allowed"


def _evaluate(node: Node, policy: LicensePolicy) -> tuple:
    if isinstance(node, LicenseNode):
        return _classify_leaf(node, policy)
    results = [_evaluate(o, policy) for o in node.operands]
    pick = max if isinstance(node, AndNode) else min
    status = pick((r[0] for r in results), key=_RANK.__getitem__)
    reasons = [r[1] for r in results if r[0] == status]
    return status, "; ".join(reasons)


def evaluate_expression(expression: Union[str, Node], policy: LicensePolicy) -> tuple:
    """Return ``(decision, reason)`` for one expression under ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def evaluate_component(
    name: str, expression: Optional[str], policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component; invalid or missing expressions are denied."""
    if expression is None or not str(expression).strip():
        return ComponentDecision(name, str(expression or ""), DENY, "missing license expression")
    try:
        decision, reason = evaluate_expression(expression, policy)
    except LicenseSyntaxError as exc:
        return ComponentDecision(name, expression, DENY, f"invalid license expression: {exc}")
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(
    components: Union[Mapping[str, Optional[str]], Iterable[tuple]], policy: LicensePolicy
) -> GateResult:
    """Evaluate ``{name: expression}`` (or ``(name, expression)`` pairs)."""
    items = components.items() if isinstance(components, Mapping) else components
    return GateResult(tuple(evaluate_component(n, e, policy) for n, e in items))

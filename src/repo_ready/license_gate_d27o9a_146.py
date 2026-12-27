"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception-id )?
    primary    := license-id | "(" expression ")"

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operator keywords
are case-insensitive; license and exception identifiers match in upper and
lower case.  Anything that is not a well-formed expression (unbalanced
parentheses, dangling operators, unknown operators such as ``XOR``, stray
characters) raises :class:`LicenseExpressionError` -- the gate never guesses.

Policy decisions
----------------
Each license is judged on its own first:

- ``deny`` if it is on the denylist, or on no list at all;
- ``review`` if it is on the copyleft review list;
- ``allow`` if it is on the allowlist.

When several lists name the same license the strictest wins
(deny > review > allow).  A ``LICENSE WITH EXCEPTION`` term is looked up as a
whole first; if no list names the whole term, the base license alone decides.

The combined result is ordered ``allow < review < deny``: ``OR`` takes the
best of its operands (the minimum), ``AND`` the worst (the maximum).

A component whose license is missing or malformed is denied with a reason;
the other components are still judged.  :func:`evaluate_inventory` returns a
:class:`LicenseGateReport` whose ``passed`` flag is true only when every
component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicensePolicy",
    "License",
    "WithException",
    "AndExpr",
    "OrExpr",
    "Expr",
    "ComponentDecision",
    "LicenseGateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license identifier, e.g. ``MIT`` or ``GPL-2.0-only+``."""

    id: str


@dataclass(frozen=True)
class WithException:
    """``license WITH exception``; ``license`` is a :class:`License`."""

    license: License
    exception: str


@dataclass(frozen=True)
class AndExpr:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class OrExpr:
    left: "Expr"
    right: "Expr"


Expr = Union[License, WithException, AndExpr, OrExpr]


# --------------------------------------------------------------------------
# Tokenizer and parser
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<ident>[A-Za-z0-9][A-Za-z0-9.\-:]*\+?)
    """,
    re.VERBOSE,
)

_KEYWORDS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "ident", "lparen", "rparen", "AND", "OR", "WITH", "end"
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos]!r} at position {pos} in {text!r}"
            )
        kind = match.lastgroup
        value = match.group()
        if kind != "ws":
            if kind == "ident" and value.upper() in _KEYWORDS:
                tokens.append(_Token(value.upper(), value, pos))
            else:
                tokens.append(_Token(kind or "", value, pos))
        pos = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._i = 0

    def _peek(self) -> _Token:
        return self._tokens[self._i]

    def _advance(self) -> _Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def _error(self, message: str, tok: _Token) -> LicenseExpressionError:
        where = "end of expression" if tok.kind == "end" else f"{tok.text!r} at position {tok.pos}"
        return LicenseExpressionError(f"{message} ({where}) in {self._text!r}")

    def parse(self) -> Expr:
        if self._peek().kind == "end":
            raise self._error("empty license expression", self._peek())
        node = self._expression()
        tok = self._peek()
        if tok.kind == "rparen":
            raise self._error("unbalanced ')'", tok)
        if tok.kind == "ident":
            raise self._error("unknown operator or unexpected identifier", tok)
        if tok.kind != "end":
            raise self._error("unexpected token", tok)
        return node

    def _expression(self) -> Expr:
        node = self._and_expr()
        while self._peek().kind == "OR":
            self._advance()
            node = OrExpr(node, self._and_expr())
        return node

    def _and_expr(self) -> Expr:
        node = self._with_expr()
        while self._peek().kind == "AND":
            self._advance()
            node = AndExpr(node, self._with_expr())
        return node

    def _with_expr(self) -> Expr:
        node = self._primary()
        if self._peek().kind == "WITH":
            self._advance()
            tok = self._peek()
            if tok.kind != "ident" or tok.text.upper() in _KEYWORDS:
                raise self._error("WITH must be followed by an exception identifier", tok)
            if isinstance(node, WithException):
                raise self._error("a WITH exception cannot take another WITH", tok)
            self._advance()
            if not isinstance(node, License):
                raise self._error("WITH applies only to a license identifier", tok)
            node = WithException(node, tok.text)
        return node

    def _primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == "ident":
            self._advance()
            return License(tok.text)
        if tok.kind == "lparen":
            self._advance()
            inner = self._expression()
            close = self._peek()
            if close.kind != "rparen":
                raise self._error("missing ')'", close)
            self._advance()
            return inner
        if tok.kind == "end":
            raise self._error("expected a license identifier", tok)
        raise self._error("expected a license identifier or '('", tok)


def parse_expression(text: str) -> Expr:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any malformed input.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm(item: str) -> str:
    """Canonical key: whitespace collapsed and case folded."""
    return " ".join(item.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of license ids.

    Entries may be plain ids (``GPL-2.0-only``) or whole ``WITH`` terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in self.review))

    def classify(self, key: str) -> str | None:
        """Decision named by the lists for an exact key, or None if unnamed."""
        k = _norm(key)
        if k in self.denied:
            return DENY
        if k in self.review:
            return REVIEW
        if k in self.allowed:
            return ALLOW
        return None


def _decide_leaf(node: Expr, policy: LicensePolicy) -> tuple[str, str]:
    """Return (decision, reason) for a License or WithException leaf."""
    if isinstance(node, WithException):
        whole = f"{node.license.id} WITH {node.exception}"
        named = policy.classify(whole)
        if named is not None:
            return named, f"{whole} is listed as {named}"
        base = node.license.id
        decision = policy.classify(base)
        if decision is None:
            return DENY, f"{base} is on no policy list"
        return decision, f"{base} is {decision}"
    decision = policy.classify(node.id)
    if decision is None:
        return DENY, f"{node.id} is on no policy list"
    return decision, f"{node.id} is {decision}"


def _evaluate(node: Expr, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, (License, WithException)):
        return _decide_leaf(node, policy)
    left_dec, left_why = _evaluate(node.left, policy)
    right_dec, right_why = _evaluate(node.right, policy)
    if isinstance(node, OrExpr):
        # OR: consumer picks the best option.
        best = left_dec if _RANK[left_dec] <= _RANK[right_dec] else right_dec
        why = left_why if best == left_dec else right_why
        return best, f"OR picks {best}: {why}"
    # AndExpr: all parts apply, so the worst one wins.
    worst = left_dec if _RANK[left_dec] >= _RANK[right_dec] else right_dec
    why = left_why if worst == left_dec else right_why
    return worst, f"AND is {worst}: {why}"


def evaluate_expression(text: str, policy: LicensePolicy) -> tuple[str, str]:
    """Evaluate an SPDX expression; return ``(decision, reason)``.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _evaluate(parse_expression(text), policy)


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str | None
    decision: str  # allow | review | deny
    reason: str


@dataclass(frozen=True)
class LicenseGateReport:
    decisions: tuple[ComponentDecision, ...] = ()
    passed: bool = True
    counts: Mapping[str, int] = field(default_factory=dict)


def _decide_component(record: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(record.get("name") or "")
    version = str(record.get("version") or "")
    raw = record.get("license")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(name, version, None, DENY, "license is missing")
    if not isinstance(raw, str):
        return ComponentDecision(name, version, None, DENY, "license is malformed: not a string")
    try:
        decision, reason = evaluate_expression(raw, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, raw, DENY, f"license is malformed: {exc}")
    return ComponentDecision(name, version, raw, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]],
    policy: LicensePolicy,
) -> LicenseGateReport:
    """Judge every component; the gate passes only if all are ``allow``.

    Each record is a mapping with ``name``, optional ``version`` and
    ``license`` (an SPDX expression).  Malformed components are denied with a
    reason and do not stop the others from being judged.
    """
    decisions = tuple(_decide_component(dict(rec), policy) for rec in components)
    counts = {ALLOW: 0, REVIEW: 0, DENY: 0}
    for d in decisions:
        counts[d.decision] += 1
    passed = counts[REVIEW] == 0 and counts[DENY] == 0
    return LicenseGateReport(decisions=decisions, passed=passed, counts=counts)

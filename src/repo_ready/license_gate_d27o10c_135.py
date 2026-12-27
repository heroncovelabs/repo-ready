"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

``AND`` binds tighter than ``OR`` and parentheses group.  Malformed input and
unknown operators raise :class:`LicenseSyntaxError` or
:class:`UnknownOperatorError`; both derive from :class:`LicenseExpressionError`.

Policy decisions (see :class:`LicensePolicy`):

- a license is judged alone, unless a ``LICENSE WITH EXCEPTION`` pair is named
  in one of the lists, in which case that whole pair is judged instead;
- a single license is ``deny`` when it is on the denylist or on no list at all,
  ``review`` when it is on the copyleft review list, and ``allow`` when it is on
  the allowlist; the denylist wins over the other lists;
- ``OR`` takes the best (least restrictive) of its operands, ``AND`` the worst.

Identifiers and policy entries match case-insensitively.  A component whose
license is missing or malformed is denied with a reason, and the remaining
components are still judged.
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
    "LicenseSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "Expression",
    "parse_license_expression",
    "LicensePolicy",
    "ComponentDecision",
    "InventoryReport",
    "decide_license",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Ranking used to combine decisions: lower is better for the consumer.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_MAX_DEPTH = 64
_KEYWORDS = {"AND", "OR", "WITH"}
_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:_]*")
_SYMBOL_OPERATORS = set("&|,;!/\\")


class LicenseExpressionError(ValueError):
    """Base class for every failure to parse a license expression."""


class LicenseSyntaxError(LicenseExpressionError):
    """The expression is malformed (empty, unbalanced, dangling operator, ...)."""


class UnknownOperatorError(LicenseExpressionError):
    """The expression uses an operator that is not AND, OR or WITH."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"

    @property
    def key(self) -> str:
        """Normalised policy key: upper case, single spaces."""
        return _normalise(str(self))


@dataclass(frozen=True)
class And:
    left: "Expression"
    right: "Expression"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: "Expression"
    right: "Expression"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[License, And, Or]


def _normalise(text: str) -> str:
    return " ".join(text.split()).upper()


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        elif ch in _SYMBOL_OPERATORS:
            raise UnknownOperatorError(f"unknown operator {ch!r} in license expression")
        else:
            m = _IDENT_RE.match(text, i)
            if m is None:
                raise LicenseSyntaxError(f"invalid character {ch!r} in license expression")
            tokens.append(m.group(0))
            i = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        tok = self._peek()
        if tok is None:
            raise LicenseSyntaxError("unexpected end of license expression")
        self._pos += 1
        return tok

    def parse(self) -> Expression:
        expr = self._expression(0)
        tok = self._peek()
        if tok is not None:
            if tok == ")":
                raise LicenseSyntaxError("unbalanced ')' in license expression")
            self._raise_unexpected(tok)
        return expr

    def _raise_unexpected(self, tok: str) -> None:
        if tok.upper() in _KEYWORDS or tok in ("(", ")"):
            raise LicenseSyntaxError(f"unexpected {tok!r} in license expression")
        raise UnknownOperatorError(f"unknown operator {tok!r} in license expression")

    def _expression(self, depth: int) -> Expression:
        left = self._and_expr(depth)
        while self._peek() is not None and self._peek().upper() == "OR":
            self._next()
            left = Or(left, self._and_expr(depth))
        return left

    def _and_expr(self, depth: int) -> Expression:
        left = self._term(depth)
        while self._peek() is not None and self._peek().upper() == "AND":
            self._next()
            left = And(left, self._term(depth))
        return left

    def _term(self, depth: int) -> Expression:
        if depth >= _MAX_DEPTH:
            raise LicenseSyntaxError("license expression is nested too deeply")
        tok = self._next()
        if tok == "(":
            inner = self._expression(depth + 1)
            if self._peek() != ")":
                raise LicenseSyntaxError("missing ')' in license expression")
            self._next()
            return inner
        if tok == ")" or tok.upper() in _KEYWORDS:
            raise LicenseSyntaxError(f"expected a license identifier, found {tok!r}")
        if not _IDENT_RE.fullmatch(tok):
            raise LicenseSyntaxError(f"invalid license identifier {tok!r}")
        exception = None
        if self._peek() is not None and self._peek().upper() == "WITH":
            self._next()
            exc = self._peek()
            if exc is None or exc == ")" or exc == "(" or exc.upper() in _KEYWORDS:
                raise LicenseSyntaxError(f"WITH must be followed by an exception id after {tok!r}")
            if not _IDENT_RE.fullmatch(exc):
                raise LicenseSyntaxError(f"invalid exception identifier {exc!r}")
            self._next()
            exception = exc
        return License(tok, exception)


def parse_license_expression(text: str) -> Expression:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for operators other than AND, OR and WITH.
    """
    if not isinstance(text, str):
        raise LicenseSyntaxError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseSyntaxError("empty license expression")
    return _Parser(tokens).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license keys.

    Entries are either bare identifiers (``GPL-2.0-only``) or whole
    ``LICENSE WITH EXCEPTION`` pairs.  Matching is case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm_set(self.allowed))
        object.__setattr__(self, "denied", _norm_set(self.denied))
        object.__setattr__(self, "copyleft_review", _norm_set(self.copyleft_review))


def _norm_set(items: Iterable[str]) -> frozenset[str]:
    return frozenset(_normalise(str(item)) for item in items)


def _decide_key(key: str, policy: LicensePolicy) -> str | None:
    """Decision for one exact policy key, or ``None`` if no list names it."""
    if key in policy.denied:
        return DENY
    if key in policy.copyleft_review:
        return REVIEW
    if key in policy.allowed:
        return ALLOW
    return None


def decide_license(lic: License, policy: LicensePolicy) -> str:
    """Judge one license.  A ``WITH`` pair named as a whole takes precedence."""
    if lic.exception is not None:
        whole = _decide_key(lic.key, policy)
        if whole is not None:
            return whole
    alone = _decide_key(_normalise(lic.identifier), policy)
    return DENY if alone is None else alone


def evaluate_expression(expr: Expression, policy: LicensePolicy) -> str:
    """Combine per-license decisions: OR takes the best, AND the worst."""
    if isinstance(expr, License):
        return decide_license(expr, policy)
    left = evaluate_expression(expr.left, policy)
    right = evaluate_expression(expr.right, policy)
    if isinstance(expr, Or):
        return min(left, right, key=_RANK.__getitem__)
    if isinstance(expr, And):
        return max(left, right, key=_RANK.__getitem__)
    raise TypeError(f"unsupported expression node: {expr!r}")


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class InventoryReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (review and deny both fail)."""
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Judge one component record (``name``, optional ``version``, ``license``).

    Never raises for bad license data: a missing or malformed license is denied
    with a reason.
    """
    name = str(component.get("name") or "")
    version_raw = component.get("version")
    version = None if version_raw is None else str(version_raw)
    license_raw = component.get("license")
    if license_raw is None or (isinstance(license_raw, str) and not license_raw.strip()):
        return ComponentDecision(name, version, None, DENY, "missing license")
    if not isinstance(license_raw, str):
        return ComponentDecision(name, version, str(license_raw), DENY, "malformed license: not a string")
    try:
        expr = parse_license_expression(license_raw)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, license_raw, DENY, f"malformed license: {exc}")
    decision = evaluate_expression(expr, policy)
    return ComponentDecision(name, version, license_raw, decision, f"{expr} -> {decision}")


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> InventoryReport:
    """Judge every component in an inventory, preserving input order."""
    return InventoryReport(tuple(evaluate_component(c, policy) for c in components))

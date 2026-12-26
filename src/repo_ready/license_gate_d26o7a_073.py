"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over the grammar::

    or_expr    := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ["WITH" exception-id]
    primary    := "(" or_expr ")" | license-id

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are case-sensitive upper case.  Anything else -- an unknown operator
such as ``XOR`` or lower-case ``and``, a stray character, unbalanced
parentheses, a dangling operator -- raises :class:`LicenseExpressionError`.

:func:`satisfies` evaluates an expression against a set of accepted license
ids.  :func:`evaluate_inventory` gates a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` when the license (or the full ``WITH`` term) is denylisted;
- ``allow`` when the full ``WITH`` term is allowlisted;
- ``review`` when the license is on the copyleft-review list;
- ``allow`` when the license is allowlisted;
- ``deny`` otherwise, so unknown licenses fail closed.

``OR`` picks the least restrictive operand and ``AND`` the most restrictive,
ordered ``allow < review < deny``.  A missing or malformed expression denies
the component.  License ids match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "decide_expression",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    id: str
    exception: str | None = None

    @property
    def term(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Expression, ...]


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            offending = text[pos:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {offending!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._text!r}")
        self._pos += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        primary = self._primary()
        if self._peek() != "WITH":
            return primary
        self._pos += 1
        if not isinstance(primary, License):
            raise LicenseExpressionError(f"WITH must follow a license id in {self._text!r}")
        exception = self._identifier("exception id")
        return License(primary.id, exception)

    def _primary(self) -> Expression:
        if self._peek() == "(":
            self._pos += 1
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        return License(self._identifier("license id"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def _as_node(expression: str | Expression) -> Expression:
    if isinstance(expression, (License, And, Or)):
        return expression
    return parse_expression(expression)


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be met using only *accepted* licenses.

    A ``WITH`` term is accepted when either its full term or its license id is
    in *accepted*.
    """
    node = _as_node(expression)
    accepted_keys = {item.casefold() for item in accepted}

    def walk(current: Expression) -> bool:
        if isinstance(current, License):
            return current.term.casefold() in accepted_keys or current.id.casefold() in accepted_keys
        if isinstance(current, And):
            return all(walk(operand) for operand in current.operands)
        return any(walk(operand) for operand in current.operands)

    return walk(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids (or full ``WITH`` terms) grouped by policy treatment."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review"):
            values = getattr(self, field)
            object.__setattr__(self, field, frozenset(value.casefold() for value in values))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(REVIEW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return all(item.decision == ALLOW for item in self.decisions)


def _decide_license(license: License, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    term = license.term
    term_key, id_key = term.casefold(), license.id.casefold()
    if term_key in policy.denylist or id_key in policy.denylist:
        return DENY, (f"{term}: denylisted",)
    if license.exception is not None and term_key in policy.allowlist:
        return ALLOW, (f"{term}: allowlisted",)
    if id_key in policy.copyleft_review:
        return REVIEW, (f"{term}: copyleft requires review",)
    if id_key in policy.allowlist:
        return ALLOW, (f"{term}: allowlisted",)
    return DENY, (f"{term}: not allowlisted",)


def decide_expression(expression: str | Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the policy decision and its reasons for one license expression."""
    node = _as_node(expression)
    if isinstance(node, License):
        return _decide_license(node, policy)
    results = [decide_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _RANK[result[0]])
    worst = max(results, key=lambda result: _RANK[result[0]])[0]
    reasons = tuple(reason for decision, found in results if decision == worst for reason in found)
    return worst, reasons


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) against *policy*.

    Missing or malformed license expressions deny the component.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        if expression is None or (isinstance(expression, str) and not expression.strip()):
            decision, reasons = DENY, ("no license declared",)
            expression = ""
        else:
            try:
                decision, reasons = decide_expression(expression, policy)  # type: ignore[arg-type]
            except LicenseExpressionError as error:
                decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, version, str(expression), decision, reasons))
    return GateReport(tuple(decisions))

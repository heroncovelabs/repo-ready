"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := "(" or_expr ")" | license ["WITH" exception]

Operators must be written in upper case.  Anything else -- an unknown or
lower-case operator, a stray character, unbalanced parentheses, a missing
operand -- raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`satisfies` evaluates an expression against a set of accepted licenses.
:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` if it is on the denylist, or on no list at all (fail-closed);
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist.

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  A component whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

# Ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"[()]|[A-Za-z0-9.:+\-]+")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    @property
    def key(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple[Expression, ...]


Expression = Union[License, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos]!r} at offset {pos}"
            )
        tokens.append(match.group())
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        expression = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._pos += 1
        exception = self._identifier(self._next(), "exception identifier")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, what: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {what} {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return _Parser(tokens).parse()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be complied with using only *accepted*.

    Entries of *accepted* match a term by identifier or by its full
    ``"<license> WITH <exception>"`` key, case-insensitively.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {name.casefold() for name in accepted}

    def walk(node: Expression) -> bool:
        if isinstance(node, License):
            return bool(_term_keys(node) & accepted_keys)
        if isinstance(node, Conjunction):
            return all(walk(operand) for operand in node.operands)
        return any(walk(operand) for operand in node.operands)

    return walk(tree)


def _term_keys(term: License) -> set[str]:
    return {term.identifier.casefold(), term.key.casefold()}


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(name.casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are identifiers or ``"<id> WITH <exception>"``."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = _term_keys(term)
        if keys & self.denylist:
            return "deny", f"{term.key} is on the denylist"
        if keys & self.copyleft_review:
            return "review", f"{term.key} requires copyleft review"
        if keys & self.allowlist:
            return "allow", f"{term.key} is on the allowlist"
        return "deny", f"{term.key} is not on any policy list"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def outcome(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review,
        otherwise ``pass``."""
        worst = max((DECISIONS.index(d.decision) for d in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.decide_term(node)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    ranks = [DECISIONS.index(decision) for decision, _ in results]
    if isinstance(node, Conjunction):
        decision = DECISIONS[max(ranks)]
        reasons = tuple(r for d, rs in results if d == decision for r in rs)
        return decision, reasons
    return results[ranks.index(min(ranks))]


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``{"name": ..., "license": ...}``) under *policy*."""
    decisions = []
    for component in components:
        name = component.get("name", "<unnamed>")
        expression = component.get("license") or ""
        try:
            decision, reasons = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as exc:
            decision, reasons = "deny", (f"malformed license expression: {exc}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))

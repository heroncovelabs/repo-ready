"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``,
then ``OR``; parentheses override precedence and may nest freely::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

Operators are matched case-sensitively in upper case, as SPDX requires.
Anything else, such as a dangling operator, unbalanced parentheses, an
unknown operator (``XOR``, ``&``) or two licenses without an operator, raises
:class:`LicenseExpressionError`.

:func:`satisfies` evaluates an expression against a set of accepted licenses
and exceptions.  :func:`evaluate_inventory` applies a :class:`LicensePolicy`
to a component inventory and returns a :class:`PolicyReport` with one
:class:`ComponentDecision` per component.  Every license term is classified as:

- ``fail`` when it is denylisted, uses an exception that is not allowed, or
  is not allowlisted at all (the gate fails closed);
- ``review`` when it is listed as copyleft needing review;
- ``pass`` when it is allowlisted.

``OR`` picks the most favourable option and ``AND`` the least favourable one.
A component whose expression cannot be parsed fails.  License identifiers
match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "FAIL",
    "PASS",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "PolicyReport",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

PASS = "pass"
REVIEW = "review"
FAIL = "fail"

_VERDICT_RANK: dict[str, int] = {PASS: 0, REVIEW: 1, FAIL: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands must be satisfied (``AND``)."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand must be satisfied (``OR``)."""

    operands: tuple[Node, ...]


Node = License | Conjunction | Disjunction


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} in {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise self._error("unbalanced ')'")
            raise self._error(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._pos += 1
        return token

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._expression!r}")

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._next()
        if token is None:
            raise self._error("expression ends unexpectedly")
        if token == "(":
            node = self._or_expr()
            if self._next() != ")":
                raise self._error("missing ')'")
            if self._peek() == "WITH":
                raise self._error("WITH must follow a license identifier")
            return node
        if token == ")" or token in _OPERATORS:
            raise self._error(f"expected a license identifier, got {token!r}")
        if self._peek() != "WITH":
            return License(token)
        self._next()
        exception = self._next()
        if exception is None or exception in _OPERATORS or exception in ("(", ")"):
            raise self._error("WITH must be followed by an exception identifier")
        return License(token, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def satisfies(
    expression: str | Node,
    accepted_licenses: Iterable[str],
    accepted_exceptions: Iterable[str] = (),
) -> bool:
    """Return whether *expression* can be met using only the accepted licenses.

    A ``WITH`` term is met only when both its license and its exception are
    accepted.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    licenses = _fold(accepted_licenses)
    exceptions = _fold(accepted_exceptions)

    def walk(current: Node) -> bool:
        if isinstance(current, License):
            return current.identifier.casefold() in licenses and (
                current.exception is None or current.exception.casefold() in exceptions
            )
        if isinstance(current, Conjunction):
            return all(walk(operand) for operand in current.operands)
        return any(walk(operand) for operand in current.operands)

    return walk(node)


def _fold(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _fold(getattr(self, name)))

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for a single license term."""
        identifier = term.identifier.casefold()
        if identifier in self.denylist:
            return FAIL, f"{term} is denylisted"
        if term.exception is not None and term.exception.casefold() not in self.allowed_exceptions:
            return FAIL, f"exception {term.exception} is not allowed"
        if identifier in self.copyleft_review:
            return REVIEW, f"{term} requires copyleft review"
        if identifier in self.allowlist:
            return PASS, f"{term} is allowlisted"
        return FAIL, f"{term} is not allowlisted"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one component, with the reasons behind it."""

    name: str
    expression: str
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PolicyReport:
    """Per-component decisions; the gate passes when no component fails."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.verdict != FAIL for decision in self.decisions)

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict == verdict)


def _assess(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        verdict, reason = policy.classify(node)
        return verdict, (reason,)
    results = [_assess(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(results, key=lambda result: _VERDICT_RANK[result[0]])
    verdict = max((result[0] for result in results), key=_VERDICT_RANK.__getitem__)
    reasons = tuple(reason for result in results if result[0] == verdict for reason in result[1])
    return verdict, reasons


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> PolicyReport:
    """Decide every component of *inventory* (name -> SPDX expression).

    Components are reported in name order.  A component whose expression is
    malformed fails with the parse error as its reason.
    """
    decisions = []
    for name in sorted(inventory):
        expression = inventory[name]
        try:
            verdict, reasons = _assess(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            verdict, reasons = FAIL, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, verdict, reasons))
    return PolicyReport(tuple(decisions))

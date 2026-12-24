"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ("WITH" exception_id)? | "(" expression ")"

``AND`` binds tighter than ``OR``, parentheses group and ``WITH`` attaches a
license exception to a single license identifier.  Operators must be written
in upper case.  Anything else -- an unknown operator such as ``XOR``, a stray
character, an unbalanced parenthesis or a missing operand -- raises
:class:`LicenseExpressionError`; nothing malformed is ever guessed at.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list of license identifiers (matched case-insensitively).  A single license
is denied when denylisted, allowed when allowlisted, sent to review when
listed as copyleft, and denied when unknown (fail-closed).  A ``WITH`` term
is first looked up as the full ``"<id> WITH <exception>"`` string and then
by its base identifier, so a policy can allow a specific exception without
allowing the bare license.  ``OR`` lets the consumer pick the best operand and
``AND`` imposes the worst, in the order ``allow < review < deny``.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component with a missing or malformed license expression is
denied with the parse error as its reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Operation",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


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
class Operation:
    """An ``AND`` or ``OR`` over two or more operands."""

    operator: str
    operands: tuple[License | Operation, ...]

    def __str__(self) -> str:
        parts = []
        for operand in self.operands:
            text = str(operand)
            parts.append(f"({text})" if isinstance(operand, Operation) else text)
        return f" {self.operator} ".join(parts)


Node = License | Operation


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            offending = stripped[position:].lstrip()[0]
            raise LicenseExpressionError(
                f"invalid character {offending!r} in license expression {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise self._error("unbalanced ')'")
            raise self._error(f"unknown operator {token!r}")
        return node

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in license expression {self._expression!r}")

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise self._error("unexpected end")
        self._index += 1
        return token

    def _parse_or(self) -> Node:
        return self._parse_operation("OR", self._parse_and)

    def _parse_and(self) -> Node:
        return self._parse_operation("AND", self._parse_with)

    def _parse_operation(self, operator: str, parse_operand) -> Node:
        operands = [parse_operand()]
        while self._peek() == operator:
            self._index += 1
            operands.append(parse_operand())
        if len(operands) == 1:
            return operands[0]
        return Operation(operator, tuple(operands))

    def _parse_with(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._parse_or()
            if self._next() != ")":
                raise self._error("expected ')'")
            if self._peek() == "WITH":
                raise self._error("WITH must follow a license identifier")
            return node
        identifier = self._expect_identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._expect_identifier(self._next(), "exception identifier")
        return License(identifier, exception)

    def _expect_identifier(self, token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise self._error(f"expected {kind}, found {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers to allow, deny, or send to copyleft review."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, field, frozenset(key.casefold() for key in getattr(self, field)))

    def decide(self, license: License) -> Evaluation:
        """Decide a single license term, denying unknown licenses."""
        keys = [str(license)]
        if license.exception is not None:
            keys.append(license.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return Evaluation(DENY, (f"{license}: denylisted",))
            if folded in self.allowlist:
                return Evaluation(ALLOW, (f"{license}: allowlisted",))
            if folded in self.copyleft_review:
                return Evaluation(REVIEW, (f"{license}: copyleft requires review",))
        return Evaluation(DENY, (f"{license}: not in policy",))


@dataclass(frozen=True)
class Evaluation:
    """The decision for an expression and the terms that determined it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


def _evaluate(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, License):
        return policy.decide(node)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if node.operator == "OR":
        return min(results, key=lambda result: _RANK[result.decision])
    worst = max(_RANK[result.decision] for result in results)
    decisive = [result for result in results if _RANK[result.decision] == worst]
    return Evaluation(decisive[0].decision, tuple(reason for result in decisive for reason in result.reasons))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst component decision, or ``allow`` for an empty inventory."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        try:
            evaluation = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            evaluation = Evaluation(DENY, (str(error),))
        decisions.append(
            ComponentDecision(
                name=name,
                version=version,
                expression=expression if isinstance(expression, str) else "",
                decision=evaluation.decision,
                reasons=evaluation.reasons,
            )
        )
    return GateReport(tuple(decisions))

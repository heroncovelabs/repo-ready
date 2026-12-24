"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``, then
``OR``, and parentheses group sub-expressions.  Operators must be written in
upper case; license identifiers match case-insensitively.

:func:`evaluate_expression` scores an expression against a
:class:`LicensePolicy`.  Every license term gets one of the :data:`DECISIONS`:

- ``deny`` when it is on the denylist or on none of the lists (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

The denylist wins over the allowlist, which wins over the review list.  A term
with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is looked up
as a whole first and falls back to its base license.  ``AND`` takes the worst
decision of its operands, ``OR`` the best one.

:func:`evaluate_inventory` applies the policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A missing or malformed license expression denies the component.
Malformed expressions raise :class:`LicenseExpressionError` from the parser.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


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
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            char = stripped[position:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {char!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" identifier)?
        primary   := "(" or_expr ")" | identifier
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None and token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be upper case")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator or unexpected token {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        expression = self._primary()
        if self._peek() == "WITH":
            self._index += 1
            if not isinstance(expression, License):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            exception = self._identifier(self._next("an exception identifier"))
            expression = License(expression.identifier, exception)
        return expression

    def _primary(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token == "(":
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        return License(self._identifier(token))

    @staticmethod
    def _identifier(token: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be upper case")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers and ``X WITH Y`` terms match case-insensitively."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "copyleft_review"):
            folded = frozenset(_fold(entry) for entry in getattr(self, name))
            object.__setattr__(self, name, folded)

    def classify(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, list name)`` for a single license term."""
        keys = [_fold(str(license_))]
        if license_.exception is not None:
            keys.append(_fold(license_.identifier))
        for key in keys:
            if key in self.denied:
                return "deny", "denylist"
            if key in self.allowed:
                return "allow", "allowlist"
            if key in self.copyleft_review:
                return "review", "copyleft review"
        return "deny", "not allowlisted"


def _fold(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression and the license terms that determined it."""

    decision: str
    basis: tuple[str, ...]


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(tree, policy)


def _evaluate(node: Expression, policy: LicensePolicy) -> Verdict:
    if isinstance(node, License):
        decision, source = policy.classify(node)
        return Verdict(decision, (f"{node} ({source})",))
    verdicts = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, And):
        worst = max(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
        basis = tuple(term for verdict in verdicts if verdict.decision == worst for term in verdict.basis)
        return Verdict(worst, basis)
    return min(verdicts, key=lambda verdict: _RANK[verdict.decision])


@dataclass(frozen=True)
class Component:
    """One dependency of the repository and its declared license expression."""

    name: str
    version: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component."""

    name: str
    version: str
    license: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only when every component is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst component decision, ``allow`` for an empty inventory."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, denying missing or malformed licenses."""
    decisions = []
    for component in components:
        if component.license is None or not component.license.strip():
            decision, reason = "deny", "missing license expression"
        else:
            try:
                verdict = evaluate_expression(component.license, policy)
            except LicenseExpressionError as error:
                decision, reason = "deny", f"malformed license expression: {error}"
            else:
                decision, reason = verdict.decision, "; ".join(verdict.basis)
        decisions.append(
            ComponentDecision(component.name, component.version, component.license, decision, reason)
        )
    return GateReport(tuple(decisions))

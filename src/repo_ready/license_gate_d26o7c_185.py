"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``,
then ``OR``, and parentheses group.  Anything that is not a valid expression
-- an empty string, an unbalanced parenthesis, a dangling or unknown operator
such as ``XOR`` or ``&&`` -- raises :class:`LicenseExpressionError`; nothing
is guessed.

:func:`evaluate_expression` resolves a parsed expression against a
:class:`LicensePolicy` to one of the :data:`DECISIONS`:

- ``deny``: the license is on the denylist or not known to the policy at all
  (fail-closed);
- ``review``: the license is a copyleft license that needs legal review;
- ``allow``: the license is on the allowlist.

``OR`` lets the consumer pick the best option and ``AND`` imposes the worst,
so an ``OR`` yields the most permissive decision of its operands and an
``AND`` the most restrictive one.  A ``WITH`` exception listed in
:attr:`LicensePolicy.allowed_exceptions` downgrades a copyleft ``review`` to
``allow`` (e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``); it never lifts
a denylisted license.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component of a
dependency inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component without a license or
with a malformed expression is denied with the reason recorded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

DECISIONS = ("allow", "review", "deny")
_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    left: Expression
    right: Expression


@dataclass(frozen=True)
class Or:
    left: Expression
    right: Expression


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.group("bad"):
            raise LicenseExpressionError(
                f"unexpected character {text[position:].strip()[:1]!r} at offset {position}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        or_expr  := and_expr ("OR" and_expr)*
        and_expr := primary ("AND" primary)*
        primary  := "(" or_expr ")" | IDENT ["WITH" IDENT]
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        expression = self._and_expr()
        while self._peek() == "OR":
            self._next()
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._primary()
        while self._peek() == "AND":
            self._next()
            expression = And(expression, self._primary())
        return expression

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return expression
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        return License(identifier, self._identifier(self._next(), "exception identifier"))

    @staticmethod
    def _identifier(token: str | None, expected: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def _folded(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX identifiers."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _folded(getattr(self, name)))

    def classify(self, license_: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        key = license_.identifier.casefold()
        if key in self.deny:
            return "deny", f"{license_.identifier} is denylisted"
        if key in self.copyleft_review:
            exception = license_.exception
            if exception is not None and exception.casefold() in self.allowed_exceptions:
                return "allow", f"{license_.identifier} with allowed exception {exception}"
            return "review", f"{license_.identifier} is copyleft and needs review"
        if key in self.allow:
            return "allow", f"{license_.identifier} is allowlisted"
        return "deny", f"{license_.identifier} is not covered by the policy"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Resolve *expression* to a decision and the reasons that produced it."""
    if isinstance(expression, License):
        decision, reason = policy.classify(expression)
        return decision, [reason]
    left_decision, left_reasons = evaluate_expression(expression.left, policy)
    right_decision, right_reasons = evaluate_expression(expression.right, policy)
    if isinstance(expression, Or):
        if left_decision == right_decision:
            return left_decision, left_reasons + right_reasons
        if _RANK[left_decision] < _RANK[right_decision]:
            return left_decision, left_reasons
        return right_decision, right_reasons
    decision = max(left_decision, right_decision, key=_RANK.__getitem__)
    reasons = [
        reason
        for side_decision, side_reasons in ((left_decision, left_reasons), (right_decision, right_reasons))
        if side_decision == decision
        for reason in side_reasons
    ]
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The most restrictive component decision, ``allow`` when empty."""
        return max((item.decision for item in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [item for item in self.decisions if item.decision == decision]


def _decide(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    expression = component.get("license")
    if expression is None or (isinstance(expression, str) and not expression.strip()):
        return ComponentDecision(name, None, "deny", ("no license declared",))
    try:
        parsed = parse_expression(expression)  # type: ignore[arg-type]
    except LicenseExpressionError as error:
        return ComponentDecision(name, str(expression), "deny", (f"invalid license expression: {error}",))
    decision, reasons = evaluate_expression(parsed, policy)
    return ComponentDecision(name, expression, decision, tuple(reasons))  # type: ignore[arg-type]


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component of an inventory."""
    return GateReport(tuple(_decide(component, policy) for component in components))

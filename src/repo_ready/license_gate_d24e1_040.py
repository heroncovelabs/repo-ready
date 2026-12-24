"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license ["WITH" exception] | "(" or_expr ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators must be written in upper case; anything else that does not fit the
grammar (unbalanced parentheses, a missing operand, two adjacent identifiers
such as ``MIT XOR BSD-3-Clause``, stray characters) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term decides as:

1. ``deny`` when the term (``"GPL-2.0-only WITH Classpath-exception-2.0"``)
   or its license id is on the denylist;
2. ``allow`` when the full ``WITH`` term is on the allowlist;
3. ``review`` when the license id is on the copyleft-review list;
4. ``allow`` when the license id is on the allowlist;
5. ``deny`` otherwise: unknown licenses fail closed.

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  A component whose expression cannot be parsed is denied.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand's terms must be honoured."""

    left: Expression
    right: Expression


@dataclass(frozen=True)
class Or:
    """Disjunction: the licensee may choose either operand."""

    left: Expression
    right: Expression


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        word = match.group("word")
        if word is not None and word.upper() in _OPERATORS and word not in _OPERATORS:
            raise LicenseExpressionError(f"operator {word!r} must be upper case")
        tokens.append(match.group("paren") or word)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _identifier(self, kind: str) -> str:
        token = self._next(kind)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token

    def parse(self) -> Expression:
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(f"unexpected token {token!r}, expected an operator")
        return expression

    def _or_expr(self) -> Expression:
        expression = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._with_expr()
        while self._peek() == "AND":
            self._index += 1
            expression = And(expression, self._with_expr())
        return expression

    def _with_expr(self) -> Expression:
        if self._peek() == "(":
            self._index += 1
            expression = self._or_expr()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"expected ')', got {token!r}")
            return expression
        license_id = self._identifier("a license identifier")
        if self._peek() != "WITH":
            return License(license_id)
        self._index += 1
        return License(license_id, self._identifier("an exception identifier"))


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("license expression is empty")
    return _Parser(tokens).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Entries are license ids (``"MIT"``) or full exception terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).
    """

    allowed: frozenset[str]
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalize(self.allowed))
        object.__setattr__(self, "denied", _normalize(self.denied))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_license(self, term: License) -> str:
        """Return the decision for a single license term."""
        license_id = term.license_id.casefold()
        full_term = str(term).casefold()
        if full_term in self.denied or license_id in self.denied:
            return "deny"
        if term.exception is not None and full_term in self.allowed:
            return "allow"
        if license_id in self.copyleft_review:
            return "review"
        if license_id in self.allowed:
            return "allow"
        return "deny"


def _decide(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision and the license terms that determined it."""
    if isinstance(expression, License):
        return policy.decide_license(expression), (str(expression),)
    left = _decide(expression.left, policy)
    right = _decide(expression.right, policy)
    left_rank, right_rank = _DECISION_RANK[left[0]], _DECISION_RANK[right[0]]
    if left_rank == right_rank:
        return left[0], left[1] + right[1]
    pick_left = left_rank > right_rank if isinstance(expression, And) else left_rank < right_rank
    return left if pick_left else right


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    """Parse ``text`` and return its decision (one of :data:`DECISIONS`) under ``policy``."""
    return _decide(parse_expression(text), policy)[0]


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    component: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory, in component name order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``"fail"`` if any component is denied, ``"review"`` if any needs review, else ``"pass"``."""
        worst = max((_DECISION_RANK[d.decision] for d in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def components_with(self, decision: str) -> tuple[str, ...]:
        """Names of the components that received ``decision``."""
        return tuple(d.component for d in self.decisions if d.decision == decision)


_REASONS: dict[str, str] = {
    "allow": "allowed by",
    "review": "copyleft review required for",
    "deny": "denied or not allowlisted:",
}


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> GateReport:
    """Evaluate each ``component -> SPDX expression`` entry of ``inventory`` against ``policy``."""
    decisions = []
    for component in sorted(inventory):
        expression = inventory[component]
        try:
            decision, terms = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decisions.append(
                ComponentDecision(component, str(expression), "deny", f"malformed expression: {error}")
            )
            continue
        reason = f"{_REASONS[decision]} {', '.join(terms)}"
        decisions.append(ComponentDecision(component, expression, decision, reason))
    return GateReport(tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | LICENSE ["WITH" EXCEPTION]

so ``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
must be upper case; anything else that is not a well-formed expression (a
lower-case or unknown operator, a stray parenthesis, an illegal character, a
dangling operator) raises :class:`LicenseExpressionError`.

A :class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Entries are bare license identifiers (``MIT``) or full ``WITH`` terms
(``GPL-2.0-only WITH Classpath-exception-2.0``) and match case-insensitively.
A single license term is decided by checking its full ``WITH`` term first and
then its base license; for each candidate the denylist wins over the
allowlist, which wins over the review list.  A term matching nothing is
denied (fail-closed).  ``OR`` picks the most favourable operand and ``AND``
the least favourable one, with decisions ordered ``allow`` < ``review`` <
``deny``.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component whose expression is malformed is denied.  The gate
status is ``fail`` if any component is denied, ``review`` if any needs
copyleft review, and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "Component",
    "ComponentDecision",
    "Compound",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """Two sub-expressions joined by ``AND`` or ``OR``."""

    operator: str
    left: LicenseTerm | Compound
    right: LicenseTerm | Compound

    def __str__(self) -> str:
        return f"({self.left} {self.operator} {self.right})"


Expression = LicenseTerm | Compound


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if text[position:].isspace():
            break
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {offending!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token not in _OPERATORS and token != ")":
                raise LicenseExpressionError(f"expected an operator, got {token!r} in {self._text!r}")
            raise LicenseExpressionError(f"unexpected {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        expression = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            expression = Compound("OR", expression, self._parse_and())
        return expression

    def _parse_and(self) -> Expression:
        expression = self._parse_primary()
        while self._peek() == "AND":
            self._advance()
            expression = Compound("AND", expression, self._parse_primary())
        return expression

    def _parse_primary(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._advance() != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        license_id = self._expect_identifier(token)
        if self._peek() == "WITH":
            self._advance()
            return LicenseTerm(license_id, self._expect_identifier(self._advance()))
        return LicenseTerm(license_id)

    def _expect_identifier(self, token: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license identifier, got {token!r} in {self._text!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}; operators must be upper case")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(str(parse_expression(entry)).lower() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy from identifiers or ``WITH`` terms, normalised for matching."""
        return cls(_normalize(allow), _normalize(deny), _normalize(review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.license_id)
        for candidate in candidates:
            key = candidate.lower()
            if key in self.deny:
                return DENY, f"{candidate} is denylisted"
            if key in self.allow:
                return ALLOW, f"{candidate} is allowlisted"
            if key in self.review:
                return REVIEW, f"{candidate} requires copyleft review"
        return DENY, f"{term} is not allowlisted"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return the ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    rank_left, rank_right = _DECISION_RANK[left[0]], _DECISION_RANK[right[0]]
    if expression.operator == "OR":
        return left if rank_left <= rank_right else right
    return left if rank_left >= rank_right else right


@dataclass(frozen=True)
class Component:
    """A dependency with its declared SPDX license expression."""

    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        found = {item.decision for item in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _as_component(item: Component | Mapping[str, str]) -> Component:
    if isinstance(item, Component):
        return item
    return Component(name=item["name"], license=item.get("license", ""), version=item.get("version", ""))


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]],
    policy: LicensePolicy,
) -> GateReport:
    """Decide every component of an inventory; malformed expressions are denied."""
    decisions: list[ComponentDecision] = []
    for item in components:
        component = _as_component(item)
        try:
            decision, reason = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"invalid license expression: {error}"
        decisions.append(ComponentDecision(component, decision, reason))
    return GateReport(tuple(decisions))

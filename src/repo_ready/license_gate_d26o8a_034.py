"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license ["WITH" exception] | "(" or_expr ")"

Operators are case-sensitive, as in the SPDX specification.  Anything the
parser does not understand (an empty expression, an unbalanced parenthesis,
a lowercase or unknown operator such as ``XOR``, an invalid character) raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` when it is on the denylist, or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

The denylist wins over the review list, which wins over the allowlist.  A
``LICENSE WITH EXCEPTION`` term is first looked up in full, so a policy can
allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``, and otherwise by
its license alone.  ``OR`` takes the most permissive branch and ``AND`` the
most restrictive one.  A malformed expression is decided ``deny``.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "decide_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands must be satisfied."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.group("bad") is not None:
            offset = match.start("bad") if match else position
            raise LicenseExpressionError(f"invalid character {text[offset]!r} at position {offset}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        license_id = self._identifier(token, "a license")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._index += 1
        exception = self._identifier(self._next("an exception"), "an exception")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _lookup: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lookup: dict[str, str] = {}
        # Later lists override earlier ones: deny beats review beats allow.
        for decision, terms in (("allow", self.allow), ("review", self.copyleft_review), ("deny", self.deny)):
            for term in terms:
                lookup[_normalize(term)] = decision
        object.__setattr__(self, "_lookup", lookup)

    def decide_term(self, term: LicenseTerm) -> str:
        """Return the decision for one license term; unlisted terms are denied."""
        if term.exception is not None:
            decision = self._lookup.get(_normalize(str(term)))
            if decision is not None:
                return decision
        return self._lookup.get(_normalize(term.license_id), "deny")


def _normalize(term: str) -> str:
    return " ".join(term.split()).casefold()


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[LicenseTerm, ...]]:
    """Return the decision for *expression* and the license terms that drive it."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression), (expression,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(results, key=lambda result: _DECISION_RANK[result[0]])
    decision = max((result[0] for result in results), key=_DECISION_RANK.__getitem__)
    terms = tuple(term for result in results if result[0] == decision for term in result[1])
    return decision, terms


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus an overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


_REASONS = {
    "allow": "allowed: {terms}",
    "review": "copyleft review required: {terms}",
    "deny": "denied or not allowlisted: {terms}",
}


def decide_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied."""
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", f"malformed license expression: {error}")
    decision, terms = evaluate_expression(parsed, policy)
    reason = _REASONS[decision].format(terms=", ".join(sorted({str(term) for term in terms})))
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(
    components: Mapping[str, str] | Iterable[tuple[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate ``name -> SPDX expression`` components against *policy*."""
    items = components.items() if isinstance(components, Mapping) else components
    return GateReport(tuple(decide_component(name, expression, policy) for name, expression in items))

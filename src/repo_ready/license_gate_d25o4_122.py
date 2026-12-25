"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license_id [ "WITH" exception_id ]
                | "(" expression ")"

Operators are the upper-case keywords ``AND``, ``OR`` and ``WITH``.  Anything
else between two terms (``XOR``, lower-case ``and``, ``&``, ``|``, ...),
unbalanced parentheses, dangling operators and empty input raise
:class:`LicenseExpressionError` -- the parser never guesses.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Each license term resolves to ``deny``, ``review`` or ``allow``: the
exact term (``"GPL-2.0-only WITH Classpath-exception-2.0"``) is looked up
before its bare license id, and within one key the denylist wins over the
review list, which wins over the allowlist.  A term matching no list is
denied, so unknown licenses fail closed.  ``OR`` lets the consumer pick the
most permissive option and ``AND`` imposes the most restrictive one.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns one :class:`ComponentDecision` per component plus an overall gate
status: ``fail`` if any component is denied, ``review`` if any needs
copyleft review, otherwise ``pass``.  A component with a missing or
malformed license expression is denied with the parse error as its reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Higher rank is more restrictive: AND takes the maximum, OR the minimum.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if text[position:].isspace():
            break
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[0]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} in {text!r}"
            )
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
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
        if token is not None:
            raise LicenseExpressionError(
                f"unknown operator {token!r} in {self._text!r}"
            )
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                f"unexpected end of expression in {self._text!r}"
            )
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            token = self._peek()
            if token is None:
                raise LicenseExpressionError(f"unbalanced '(' in {self._text!r}")
            if token != ")":
                raise LicenseExpressionError(
                    f"unknown operator {token!r} in {self._text!r}"
                )
            self._advance()
            if self._peek() == "WITH":
                raise LicenseExpressionError(
                    f"WITH must follow a single license id in {self._text!r}"
                )
            return expression
        license_id = self._expect_identifier(token)
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        return LicenseTerm(license_id, self._expect_identifier(self._advance()))

    def _expect_identifier(self, token: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected a license id but found {token!r} in {self._text!r}"
            )
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"expression must be a string, not {type(text).__name__}"
        )
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; matching is case-insensitive and unknown terms are denied."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term)]
        if term.exception is not None:
            keys.append(term.license_id)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return DENY, f"{key} is denylisted"
            if folded in self.copyleft_review:
                return REVIEW, f"{key} requires copyleft review"
            if folded in self.allowlist:
                return ALLOW, f"{key} is allowlisted"
        return DENY, f"{term} is not covered by the policy"


def evaluate_expression(
    expression: Expression, policy: LicensePolicy
) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(results, key=lambda result: _RANK[result[0]])
    return max(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    status: str
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    license_text = component.get("license")
    if not isinstance(license_text, str) or not license_text.strip():
        return ComponentDecision(name, version, "", DENY, "no license declared")
    try:
        decision, reason = evaluate_expression(parse_expression(license_text), policy)
    except LicenseExpressionError as error:
        decision, reason = DENY, f"malformed license expression: {error}"
    return ComponentDecision(name, version, license_text, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) under ``policy``."""
    decisions = tuple(_decide_component(component, policy) for component in components)
    outcomes = {decision.decision for decision in decisions}
    if DENY in outcomes:
        status = "fail"
    elif REVIEW in outcomes:
        status = "review"
    else:
        status = "pass"
    return GateReport(status, decisions)

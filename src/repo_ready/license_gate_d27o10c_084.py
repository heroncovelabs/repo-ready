"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ("WITH" exception_id)? | "(" or_expr ")"

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses group.
Operators are case-sensitive upper-case words as the SPDX specification
requires.  Anything else -- an unknown operator such as ``XOR``, a stray
character such as ``&`` or ``/``, unbalanced parentheses, a dangling operator
or an empty expression -- raises :class:`LicenseExpressionError`; the parser
never guesses.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is ``deny`` when denylisted,
``review`` when it is listed for copyleft review, ``allow`` when allowlisted
and ``deny`` otherwise (fail-closed).  A term with an exception is first
looked up by its full ``"<id> WITH <exception>"`` form, so a policy may allow
``GPL-2.0-only WITH Classpath-exception-2.0`` while ``GPL-2.0-only`` alone
still needs review.  ``OR`` lets the consumer pick the most permissive
operand and ``AND`` imposes the most restrictive one.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component whose expression
cannot be parsed is denied.  The gate passes only when every component is
allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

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
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} in license expression {text!r}"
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
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                self._fail("unbalanced ')'")
            if token not in _OPERATORS:
                self._fail(f"unknown operator {token!r}")
            self._fail(f"unexpected {token!r}")
        return expression

    def _fail(self, message: str) -> None:
        raise LicenseExpressionError(f"{message} in license expression {self._text!r}")

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            self._fail("unexpected end")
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
            if self._advance() != ")":
                self._fail("expected ')'")
            if self._peek() == "WITH":
                self._fail("WITH must follow a license identifier")
            return expression
        license_id = self._expect_identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception identifier")
        return LicenseTerm(license_id, exception)

    def _expect_identifier(self, token: str, what: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            self._fail(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any malformed input."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists matched case-insensitively; unlisted licenses are denied."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> str:
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY
            if key in self.copyleft_review:
                return REVIEW
            if key in self.allowlist:
                return ALLOW
        return DENY


@dataclass(frozen=True)
class Verdict:
    """A decision plus the license terms that determined it."""

    decision: str
    licenses: tuple[str, ...]


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> Verdict:
    """Decide an expression: ``OR`` takes the best operand, ``AND`` the worst."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, LicenseTerm):
        return Verdict(policy.decide_term(node), (str(node),))
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpression):
        return min(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])
    if worst.decision != ALLOW:
        return worst
    return Verdict(ALLOW, tuple(name for verdict in verdicts for name in verdict.licenses))


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.decision == ALLOW for decision in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


_REASONS = {
    ALLOW: "allowed by policy",
    REVIEW: "requires copyleft review",
    DENY: "denied or not allowlisted",
}


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    decisions = []
    for component in components:
        try:
            verdict = evaluate_expression(component.license_expression, policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"invalid license expression: {error}"
        else:
            decision = verdict.decision
            reason = f"{_REASONS[decision]}: {', '.join(verdict.licenses)}"
        decisions.append(
            ComponentDecision(component.name, component.license_expression, decision, reason)
        )
    return GateReport(tuple(decisions))

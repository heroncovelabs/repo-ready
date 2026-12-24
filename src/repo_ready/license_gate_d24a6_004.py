"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser that follows the
SPDX grammar::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

so ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are
case-sensitive and must be upper case.  Anything else (an unknown operator
such as ``XOR`` or ``and``, unbalanced parentheses, a dangling operator, an
unexpected character) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks every component of an inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term gets one of the
:data:`DECISIONS`:

- ``deny``: the term is denylisted or not allowlisted at all;
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is allowlisted.

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
first matched as a whole and only falls back to its base license when the
policy does not mention the full term.  Within one match, ``deny`` wins over
``review``, which wins over ``allow``.  ``AND`` takes the worst decision of its
operands and ``OR`` the best one.  The gate fails closed: a component with a
missing or malformed license expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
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

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply (conjunctive licensing)."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen (disjunctive licensing)."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "word"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r} at position {position}"
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        elif match.group("word"):
            word = match.group("word")
            kind = "operator" if word in _OPERATORS else "word"
            tokens.append(_Token(kind, word, position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0
        self._end = len(expression)

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        result = self._or_expr()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return result

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> _Token | None:
        token = self._peek()
        if token is not None:
            self._index += 1
        return token

    def _at_operator(self, operator: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "operator" and token.text == operator

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "word":
            return LicenseExpressionError(
                f"unknown operator {token.text!r} at position {token.position}"
            )
        return LicenseExpressionError(f"unexpected {token.text!r} at position {token.position}")

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._at_operator("OR"):
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._at_operator("AND"):
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next()
        if token is not None and token.kind == "(":
            inner = self._or_expr()
            closing = self._next()
            if closing is None:
                raise LicenseExpressionError(
                    f"unclosed '(' opened at position {token.position}"
                )
            if closing.kind != ")":
                raise self._unexpected(closing)
            return inner
        identifier = self._word(token, "license identifier")
        if not self._at_operator("WITH"):
            return LicenseTerm(identifier)
        self._next()
        return LicenseTerm(identifier, self._word(self._next(), "exception identifier"))

    def _word(self, token: _Token | None, expected: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at position {self._end}")
        if token.kind != "word":
            raise LicenseExpressionError(
                f"expected {expected} but found {token.text!r} at position {token.position}"
            )
        return token.text


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries match case-insensitively and may include ``WITH``."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in entries))

    def decision_for(self, entry: str) -> str | None:
        """Return the decision the lists give *entry*, or ``None`` if unlisted."""
        key = _normalize(entry)
        if key in self.denylist:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allowlist:
            return "allow"
        return None


@dataclass(frozen=True)
class Verdict:
    """The decision for an expression and why it was reached."""

    decision: str
    reason: str


_REASONS: dict[str, str] = {
    "allow": "{} is allowlisted",
    "review": "{} requires copyleft review",
    "deny": "{} is denylisted",
}


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> Verdict:
    candidates = [str(term)]
    if term.exception is not None:
        candidates.append(term.identifier)
    for candidate in candidates:
        decision = policy.decision_for(candidate)
        if decision is not None:
            return Verdict(decision, _REASONS[decision].format(candidate))
    return Verdict("deny", f"{term} is not on the allowlist")


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Evaluate a parsed (or raw) expression: ``AND`` takes the worst, ``OR`` the best."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, AndExpression):
        return max(verdicts, key=lambda verdict: _DECISION_RANK[verdict.decision])
    return min(verdicts, key=lambda verdict: _DECISION_RANK[verdict.decision])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    license: str | None
    decision: str
    reason: str

    def to_dict(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == "deny")

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == "review")

    @property
    def status(self) -> str:
        if self.denied:
            return "fail"
        if self.needs_review:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        return ComponentDecision(component.name, component.license, "deny", "no license declared")
    try:
        verdict = evaluate_expression(component.license, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(
            component.name, component.license, "deny", f"invalid license expression: {error}"
        )
    return ComponentDecision(component.name, component.license, verdict.decision, verdict.reason)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str | None]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; mappings need ``name`` and ``license`` keys."""
    decisions = []
    for component in components:
        if isinstance(component, Mapping):
            component = Component(str(component["name"]), component.get("license"))
        decisions.append(_decide(component, policy))
    return GateReport(tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser for this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

Operators are accepted in upper or lower case.  Anything else -- a stray
character, an unbalanced parenthesis, a missing operand or an unknown
operator such as ``XOR`` -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is ``deny`` when denylisted,
``review`` when it needs copyleft review, ``allow`` when allowlisted and,
failing closed, ``deny`` when it is not listed at all.  A ``WITH`` term is
first looked up as the full ``"<license> WITH <exception>"`` string, so a
policy can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while
reviewing plain ``GPL-2.0-only``.  ``AND`` takes the strictest operand and
``OR`` the most permissive one.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component and returns
a :class:`GateReport`; a component whose expression is missing or malformed
is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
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

#: Decisions ordered from most permissive to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: dict[str, str] = {
    "AND": "AND",
    "and": "AND",
    "OR": "OR",
    "or": "OR",
    "WITH": "WITH",
    "with": "WITH",
}

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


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
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH" or "ID"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        if text[position:].isspace():
            break
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offset = len(text) - len(text[position:].lstrip())
            raise LicenseExpressionError(f"unexpected character {text[offset]!r}", offset)
        start = match.start("paren") if match.group("paren") else match.start("word")
        word = match.group("word")
        if word is None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        else:
            tokens.append(_Token(_OPERATORS.get(word, "ID"), word, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            self._fail_unexpected(token)
        return expression

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _expect_operand(self, kind: str, what: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} but expression ended", len(self._text))
        if token.kind != kind:
            raise LicenseExpressionError(f"expected {what} but found {token.text!r}", token.position)
        return self._advance()

    def _fail_unexpected(self, token: _Token) -> None:
        if token.kind == "ID":
            raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        raise LicenseExpressionError(f"unexpected {token.text!r}", token.position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while (token := self._peek()) is not None and token.kind == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while (token := self._peek()) is not None and token.kind == "AND":
            self._advance()
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._advance()
            expression = self._parse_or()
            closing = self._peek()
            if closing is None:
                raise LicenseExpressionError("unbalanced '('", token.position)
            if closing.kind != ")":
                self._fail_unexpected(closing)
            self._advance()
            return expression
        license_id = self._expect_operand("ID", "a license identifier").text
        exception = None
        following = self._peek()
        if following is not None and following.kind == "WITH":
            self._advance()
            exception = self._expect_operand("ID", "an exception identifier").text
        return LicenseTerm(license_id, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (optionally ``"<license> WITH <exception>"``) per policy list."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> Verdict:
        """Decide a single license term; unlisted licenses are denied."""
        keys = [str(term), term.license_id] if term.exception else [term.license_id]
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return Verdict("deny", (f"{term}: denylisted",))
            if folded in self.copyleft_review:
                return Verdict("review", (f"{term}: copyleft review required",))
            if folded in self.allowlist:
                return Verdict("allow", (f"{term}: allowlisted",))
        return Verdict("deny", (f"{term}: not in allowlist",))


@dataclass(frozen=True)
class Verdict:
    """A decision with the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> Verdict:
    """Decide a parsed expression: ``AND`` takes the strictest, ``OR`` the most permissive."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    ranks = [_DECISION_RANK[verdict.decision] for verdict in verdicts]
    if isinstance(expression, AndExpression):
        worst = max(ranks)
        reasons = tuple(
            reason for verdict, rank in zip(verdicts, ranks) if rank == worst for reason in verdict.reasons
        )
        return Verdict(DECISIONS[worst], reasons)
    return verdicts[ranks.index(min(ranks))]


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    version: str
    license_expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        ranks = [_DECISION_RANK[item.decision] for item in self.decisions]
        return ("pass", "review", "fail")[max(ranks, default=0)]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expression = component.license_expression
    if expression is None or not expression.strip():
        verdict = Verdict("deny", ("missing license expression",))
    else:
        try:
            verdict = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            verdict = Verdict("deny", (f"invalid license expression: {error}",))
    return ComponentDecision(
        component.name, component.version, expression, verdict.decision, verdict.reasons
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, failing closed on bad expressions."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))

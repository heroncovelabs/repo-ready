"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

- ``OR`` binds loosest, ``AND`` binds tighter than ``OR``;
- ``WITH`` attaches a license exception to a single license identifier;
- parentheses group sub-expressions and may nest arbitrarily.

Operators are case-sensitive, as the SPDX specification requires.  Anything
that does not fit the grammar -- unbalanced parentheses, a dangling operator,
two identifiers without an operator, a lowercase or unknown operator such as
``XOR`` or an unexpected character -- raises :class:`LicenseExpressionError`
instead of being guessed at.

:func:`evaluate_component` and :func:`evaluate_inventory` check components
against a :class:`LicensePolicy`.  Each license term is classified as
``deny`` (denylisted, or not on any list: the gate fails closed), ``review``
(copyleft that needs legal review) or ``allow``; a term written as
``"<id> WITH <exception>"`` in a policy list takes precedence over the bare
identifier.  ``OR`` lets the consumer pick the best option and ``AND``
imposes the worst one, so an expression's decision is the minimum (``OR``) or
maximum (``AND``) of its operands in ``allow < review < deny`` order.  A
malformed or missing expression is always ``deny``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply at once."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """The consumer may choose any one operand."""

    operands: tuple[Expression, ...]


Expression = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(text.rstrip())
    while position < end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            bad = text[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {bad!r} at offset {position}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over a token list.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := term ("AND" term)*
        term      := "(" or_expr ")" | license
        license   := IDENTIFIER ["WITH" IDENTIFIER]
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._or_expr()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return expression
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        exception = self._identifier(self._advance(), "exception identifier")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, expected: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def evaluate(expression: Expression, accepts: Callable[[License], bool]) -> bool:
    """Return whether ``expression`` is satisfiable given acceptable licenses."""
    if isinstance(expression, License):
        return accepts(expression)
    if isinstance(expression, And):
        return all(evaluate(operand, accepts) for operand in expression.operands)
    return any(evaluate(operand, accepts) for operand in expression.operands)


def _normalize(terms: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(term.split()).casefold() for term in terms)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists (case-insensitive).

    Entries are SPDX identifiers or ``"<id> WITH <exception>"`` terms.  The
    denylist wins over the other lists; unlisted licenses are denied.
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, license: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        candidates = [str(license).casefold()]
        if license.exception is not None:
            candidates.append(license.identifier.casefold())
        for candidate in candidates:
            if candidate in self.deny:
                return DENY, f"{license}: denylisted"
            if candidate in self.allow:
                return ALLOW, f"{license}: allowlisted"
            if candidate in self.copyleft_review:
                return REVIEW, f"{license}: copyleft review required"
        return DENY, f"{license}: not on allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == REVIEW)


def _decide(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(expression, License):
        decision, reason = policy.classify(expression)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    return decision, tuple(reason for result in results for reason in result[1])


def evaluate_component(
    name: str, expression: object, policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component; malformed or missing expressions are denied."""
    text = expression if isinstance(expression, str) else ""
    if not text.strip():
        return ComponentDecision(name, text, DENY, ("missing license expression",))
    try:
        parsed = parse_expression(text)
    except LicenseExpressionError as error:
        return ComponentDecision(name, text, DENY, (f"invalid expression: {error}",))
    decision, reasons = _decide(parsed, policy)
    return ComponentDecision(name, text, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component in order."""
    return GateReport(
        tuple(
            evaluate_component(str(component.get("name", "")), component.get("license"), policy)
            for component in components
        )
    )

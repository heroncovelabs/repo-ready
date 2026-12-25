"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators must be
written in upper case; anything else that is not a well-formed identifier,
parenthesis or operator raises :class:`LicenseExpressionError`.  Nothing is
ever guessed: a malformed expression is rejected, never treated as allowed.

:func:`evaluate` reports whether an expression can be satisfied by a set of
acceptable licenses (``OR`` needs any operand, ``AND`` needs all of them).

:func:`evaluate_inventory` applies a :class:`LicensePolicy` (allowlist,
denylist and copyleft-review list) to a component inventory and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.  Each
``OR`` alternative of a component's expression is classified as ``deny`` (a
term is denied or not on the allowlist), ``review`` (a term needs copyleft
review) or ``allow``; the component gets the best alternative, because the
consumer may pick which ``OR`` branch to comply with.  Components without a
license or with a malformed expression are denied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_DECISION_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s+|\(|\)|[^\s()]+")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple["Expression", ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple["Expression", ...]


Expression = Union[License, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group()
        if token.isspace():
            continue
        if token not in ("(", ")") and token not in _OPERATORS:
            if token.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"operator {token!r} must be written as {token.upper()!r}"
                )
            if not _IDENTIFIER_RE.fullmatch(token):
                raise LicenseExpressionError(
                    f"unknown operator or invalid identifier {token!r}"
                )
        tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of input")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(f"expected operator, got {token!r}")
        return expression

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next("license or '('")
        if token == "(":
            expression = self._or_expr()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"expected ')', got {closing!r}")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected license or '(', got {token!r}")
        if self._peek() != "WITH":
            return License(token)
        self._pos += 1
        exception = self._next("exception identifier")
        if exception in ("(", ")") or exception in _OPERATORS:
            raise LicenseExpressionError(
                f"expected exception identifier, got {exception!r}"
            )
        return License(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _key(term: str) -> str:
    return " ".join(term.split()).casefold()


def evaluate(expression: Expression | str, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied using only *accepted* terms.

    A term matches either its full ``id WITH exception`` form or, for terms
    without an exception, its bare identifier.  Matching is case-insensitive.
    """
    if isinstance(expression, str):
        expression = parse_expression(expression)
    keys = {_key(term) for term in accepted}
    return _evaluate(expression, keys)


def _evaluate(expression: Expression, keys: set[str]) -> bool:
    if isinstance(expression, License):
        return _key(str(expression)) in keys
    results = (_evaluate(operand, keys) for operand in expression.operands)
    if isinstance(expression, AndExpression):
        return all(results)
    return any(results)


def alternatives(expression: Expression) -> list[tuple[License, ...]]:
    """Expand *expression* into its ``OR`` alternatives (disjunctive normal form)."""
    if isinstance(expression, License):
        return [(expression,)]
    if isinstance(expression, OrExpression):
        return [
            option
            for operand in expression.operands
            for option in alternatives(operand)
        ]
    options: list[tuple[License, ...]] = [()]
    for operand in expression.operands:
        options = [
            left + right for left in options for right in alternatives(operand)
        ]
    return options


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; entries are bare ids or ``id WITH exception`` terms.

    An exact ``id WITH exception`` entry takes precedence over a bare id
    entry.  At the same specificity, deny beats review beats allow.  A term
    matching no list is denied (fail-closed).
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            frozenset(_key(term) for term in allow),
            frozenset(_key(term) for term in deny),
            frozenset(_key(term) for term in copyleft_review),
        )

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [_key(str(term))]
        if term.exception is not None:
            candidates.append(_key(term.identifier))
        for key in candidates:
            if key in self.deny:
                return DENY, f"{term} is on the denylist"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{term} is on the allowlist"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """Worst component decision: ``deny``, ``review`` or ``allow``."""
        return max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(
    name: str, version: str | None, expression: str | None, policy: LicensePolicy
) -> ComponentDecision:
    """Decide a single component; malformed or missing licenses are denied."""
    if expression is None or not expression.strip():
        return ComponentDecision(
            name, version, expression, DENY, ("no license declared",)
        )
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed expression: {error}",)
        )
    best: tuple[str, tuple[str, ...]] | None = None
    for option in alternatives(parsed):
        verdicts = [policy.classify(term) for term in option]
        decision = max(
            (verdict for verdict, _ in verdicts), key=_DECISION_RANK.__getitem__
        )
        reasons = tuple(
            reason for verdict, reason in verdicts if verdict == decision
        )
        if best is None or _DECISION_RANK[decision] < _DECISION_RANK[best[0]]:
            best = (decision, reasons)
    assert best is not None
    return ComponentDecision(name, version, expression, best[0], best[1])


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate ``{"name", "version", "license"}`` records against *policy*."""
    decisions = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        raw_version = component.get("version")
        version = None if raw_version is None else str(raw_version)
        expression = component.get("license")
        if expression is not None and not isinstance(expression, str):
            decisions.append(
                ComponentDecision(
                    name, version, None, DENY, ("license must be a string",)
                )
            )
            continue
        decisions.append(evaluate_component(name, version, expression, policy))
    return GateReport(tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser with
the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators must
be written in upper case; anything that looks like an operator but is not
one (``and``, ``&&``, ``|``, ``/``, ``,`` ...) and any structural mistake
raises :class:`LicenseExpressionError` -- the parser never guesses.

:class:`LicensePolicy` classifies single license terms as ``allow``,
``review`` (copyleft that needs legal review) or ``deny``.  The denylist wins
over everything, and a term on no list is denied, so the policy fails
closed.  A ``WITH`` term is looked up by its full ``"<id> WITH <exception>"``
form first, which lets a policy allow a specific exception, and then by its
license id.  :func:`evaluate_expression` folds a tree into one decision: the
consumer may pick the best ``OR`` operand and must honour the worst ``AND``
operand, in the order ``allow < review < deny``.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A missing or malformed license expression denies the component.
The gate status is ``fail`` when any component is denied, ``review`` when
any needs review and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Callable, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Severity order used to combine decisions: OR takes the minimum, AND the maximum.
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<other>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally carrying a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Operands joined by ``AND``: every one of them applies."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: the consumer may choose one of them."""

    operands: tuple[Node, ...]


Node = Union[License, Conjunction, Disjunction]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        assert match is not None  # \S always matches a non-blank character
        position = match.end()
        if match.group("other") is not None:
            raise LicenseExpressionError(
                f"unknown operator or character {match.group('other')!r} in {expression!r}"
            )
        word = match.group("paren") or match.group("word")
        if word.upper() in _OPERATORS and word not in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {word!r}; operators must be upper case")
        tokens.append(word)
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._index < len(self._tokens):
            raise LicenseExpressionError(
                f"unexpected token {self._tokens[self._index]!r} in {self._expression!r}"
            )
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._expression!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_term()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_term(self) -> Node:
        token = self._take()
        if token == "(":
            node = self._parse_or()
            if self._take() != ")":
                raise LicenseExpressionError(f"expected ')' in {self._expression!r}")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._take()
        exception = self._identifier(self._take(), "exception")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"exception {exception!r} cannot use '+'")
        return License(identifier, exception)

    def _identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in "()" or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(
                f"expected {kind} identifier, got {token!r} in {self._expression!r}"
            )
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def evaluate_expression(node: Node, classify: Callable[[License], str]) -> str:
    """Fold *node* into one decision: best ``OR`` operand, worst ``AND`` operand."""
    if isinstance(node, License):
        return classify(node)
    decisions = [evaluate_expression(operand, classify) for operand in node.operands]
    pick = min if isinstance(node, Disjunction) else max
    return pick(decisions, key=_SEVERITY.__getitem__)


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets; matching is case-insensitive."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "review", _normalize(self.review))

    def classify(self, term: License) -> str:
        """Return the decision for one license term; unlisted terms are denied."""
        keys = [str(term).casefold(), term.identifier.casefold()]
        if any(key in self.deny for key in keys):
            return DENY
        for key in keys:
            if key in self.allow:
                return ALLOW
            if key in self.review:
                return REVIEW
        return DENY


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        worst = max((d.decision for d in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)
        return {ALLOW: "pass", REVIEW: "review", DENY: "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(name: str, expression: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, str(expression or ""), DENY, "missing license expression")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, DENY, f"malformed license expression: {error}")
    decision = evaluate_expression(node, policy.classify)
    reasons = {
        ALLOW: "license expression satisfies the allowlist",
        REVIEW: "copyleft license requires legal review",
        DENY: "license expression is denied or not allowlisted",
    }
    return ComponentDecision(name, expression, decision, reasons[decision])


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Apply *policy* to each ``{"name": ..., "license": ...}`` component record."""
    decisions = [
        _decide(str(component.get("name", "")), component.get("license"), policy)
        for component in components
    ]
    return GateReport(tuple(decisions))

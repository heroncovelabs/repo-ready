"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser:

.. code-block:: text

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators must be written in upper case.  Anything the grammar does not accept
(unbalanced parentheses, a missing operand, an unknown operator such as
``XOR`` or a lower-case ``and``) raises :class:`LicenseExpressionError`: the
parser never guesses.

A :class:`LicensePolicy` classifies each license term as ``allow``,
``review`` or ``deny``:

- a term on the denylist is ``deny``;
- a term on the copyleft-review list is ``review``;
- a term on the allowlist is ``allow``;
- anything else is ``deny`` (fail closed).

A policy entry may name a bare license (``GPL-2.0-only``) or a full term with
its exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the full term
is checked first, then the bare license.  Identifiers match
case-insensitively.  ``AND`` takes the strictest decision of its operands and
``OR`` the most lenient one, because the consumer may pick either license.

:func:`evaluate_inventory` applies a policy to a list of components and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component whose expression cannot be parsed is denied.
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
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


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
class And:
    """Conjunction: every operand applies."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose either operand."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None or match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character at offset {position} in {text!r}")
        token = match.group("paren") or match.group("word")
        if token.upper() in _OPERATORS and token not in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}: operators must be upper case")
        tokens.append(token)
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
        expression = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _expression(self) -> Expression:
        node = self._and_expr()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Expression:
        node = self._term()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._term())
        return node

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._advance() != ")":
                raise LicenseExpressionError(f"missing ')' in {self._text!r}")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() == "WITH":
            self._advance()
            return License(identifier, self._identifier(self._advance(), "exception identifier"))
        return License(identifier)

    def _identifier(self, token: str | None, expected: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._text!r}")
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, found {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(str(parse_expression(entry)).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy, normalising each entry (``X WITH Y`` or ``X``)."""
        return cls(allow=_normalize(allow), deny=_normalize(deny), review=_normalize(review))

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.identifier)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.deny:
                return "deny", f"{candidate} is on the denylist"
            if key in self.review:
                return "review", f"{candidate} requires copyleft review"
            if key in self.allow:
                return "allow", f"{candidate} is on the allowlist"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression and the reasons that determined it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression (or its text) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        decision, reason = policy.classify(expression)
        return Verdict(decision, (reason,))
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    left_rank = _DECISION_RANK[left.decision]
    right_rank = _DECISION_RANK[right.decision]
    if left_rank == right_rank:
        if isinstance(expression, And):
            return Verdict(left.decision, left.reasons + right.reasons)
        return left
    stricter, lenient = (left, right) if left_rank > right_rank else (right, left)
    return stricter if isinstance(expression, And) else lenient


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        ranks = [_DECISION_RANK[item.decision] for item in self.decisions]
        return ("pass", "review", "fail")[max(ranks, default=0)]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]],
    policy: LicensePolicy,
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", ""))
        text = str(component.get("license") or "")
        try:
            verdict = evaluate_expression(text, policy)
        except LicenseExpressionError as error:
            verdict = Verdict("deny", (f"invalid license expression: {error}",))
        decisions.append(ComponentDecision(name, text, verdict.decision, verdict.reasons))
    return GateReport(tuple(decisions))

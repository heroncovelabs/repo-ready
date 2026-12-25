"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX expression
such as ``MIT OR (Apache-2.0 AND GPL-2.0-only WITH Classpath-exception-2.0)``
into a small syntax tree using a recursive-descent parser with the SPDX
precedence rules: ``WITH`` binds tightest, then ``AND``, then ``OR``, and
parentheses group.  Operators are upper-case keywords; anything else in an
operator position (``XOR``, ``and``, ``&``, ...) raises
:class:`LicenseExpressionError`, as does every other malformed input.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy`.  Each license term is classified as

- ``deny`` when it is denylisted or not listed anywhere (fail closed);
- ``review`` when it is on the copyleft-review list, unless it carries a
  ``WITH`` exception the policy accepts as clearing the review;
- ``allow`` when it is allowlisted.

``OR`` lets the consumer pick the most favourable option and ``AND`` imposes
the least favourable one.  :func:`evaluate_inventory` applies this to a list
of components and returns a :class:`GateReport` with one decision per
component; components whose expression is missing or malformed are denied.
License and exception ids match case-insensitively and a trailing ``+``
("or later") is matched against the base id.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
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
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least favourable.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally ``+`` (or later) and ``WITH`` an exception."""

    id: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        text = self.id + ("+" if self.or_later else "")
        return f"{text} WITH {self.exception}" if self.exception else text


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_grouped(op) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_grouped(op) for op in self.operands)


Node = License | And | Or


def _grouped(node: Node) -> str:
    return f"({node})" if isinstance(node, (And, Or)) else str(node)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad"):
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX expression grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self.pos < len(self.tokens):
            token = self.tokens[self.pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self.text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self.text!r}")
        return node

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self.text!r}")
        self.pos += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self.pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._primary()]
        while self._peek() == "AND":
            self.pos += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')' in {self.text!r}")
            return node
        license_id = self._identifier(token, "license")
        or_later = license_id.endswith("+")
        license_id = license_id.removesuffix("+")
        exception = None
        if self._peek() == "WITH":
            self.pos += 1
            exception = self._identifier(self._next("an exception id"), "exception")
            if exception.endswith("+"):
                raise LicenseExpressionError(f"exception {exception!r} cannot use '+'")
        return License(license_id, or_later, exception)

    def _identifier(self, token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} id, got {token!r} in {self.text!r}")
        if token.lower() in ("and", "or", "with"):
            raise LicenseExpressionError(f"unknown operator {token!r} in {self.text!r}")
        if ":" in token and not token.startswith("DocumentRef-"):
            raise LicenseExpressionError(f"invalid {kind} id {token!r} in {self.text!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def _folded(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(i.casefold() for i in ids)


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; ids are matched case-insensitively.

    ``deny`` wins over every other list.  ``review_exceptions`` names ``WITH``
    exceptions that clear a copyleft-review license (e.g. linking exceptions).
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    review_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "review_exceptions"):
            object.__setattr__(self, name, _folded(getattr(self, name)))

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        key = term.id.casefold()
        if key in self.deny:
            return DENY, f"{term.id} is denylisted"
        if key in self.copyleft_review:
            if term.exception and term.exception.casefold() in self.review_exceptions:
                return ALLOW, f"{term} is cleared by exception {term.exception}"
            return REVIEW, f"{term} requires copyleft review"
        if key in self.allow:
            return ALLOW, f"{term.id} is allowlisted"
        return DENY, f"{term.id} is not in the policy"


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for an expression under ``policy``.

    ``OR`` picks the most favourable operand, ``AND`` the least favourable.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return policy.decide(node)
    results = [evaluate_expression(op, policy) for op in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate components (mappings with ``name``, ``version``, ``license``).

    Missing or malformed license expressions fail closed as ``deny``.
    """
    decisions = []
    for component in components:
        expression = component.get("license")
        try:
            decision, reason = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        decisions.append(
            ComponentDecision(
                name=str(component.get("name", "")),
                version=str(component.get("version", "")),
                expression="" if expression is None else str(expression),
                decision=decision,
                reason=reason,
            )
        )
    return GateReport(tuple(decisions))

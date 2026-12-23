"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses group.
Operators are matched case-sensitively in upper case, as the SPDX
specification requires.  Anything that does not fit the grammar -- a stray or
missing parenthesis, a dangling operator, an unsupported character or an
unknown operator such as ``XOR`` or lower-case ``and`` -- raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy`.  Each license term is ``allow``, ``review`` or
``deny``: a denylisted license is denied, an allowlisted license is allowed, a
copyleft license listed for review needs review, and any other license is
denied (fail-closed).  A ``WITH`` term is first looked up by its full form
(``"GPL-2.0-only WITH Classpath-exception-2.0"``) and then by its license id.
``OR`` lets the consumer pick the best option and ``AND`` imposes the worst,
using the order ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed expression is denied.  The gate passes only when every component is
allowed.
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
    "And",
    "ComponentDecision",
    "Decision",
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
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_PARENS = frozenset({"(", ")"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_grouped(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_grouped(operand) for operand in self.operands)


Node = Union[License, And, Or]


def _grouped(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        if expression[position:].strip() == "":
            break
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            offending = expression[position:].lstrip()[0]
            raise LicenseExpressionError(
                f"unsupported character {offending!r} in expression {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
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
        if self._peek() is not None:
            self._unexpected()
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                f"unexpected end of expression {self._expression!r}"
            )
        self._index += 1
        return token

    def _unexpected(self) -> None:
        token = self._peek()
        if token is not None and token not in _OPERATORS and token not in _PARENS:
            message = f"unknown operator {token!r}"
        else:
            message = f"unexpected token {token!r}"
        raise LicenseExpressionError(f"{message} in expression {self._expression!r}")

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_term(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._parse_or()
            if self._advance() != ")":
                self._index -= 1
                self._unexpected()
            return node
        if token == ")" or token in _OPERATORS:
            self._index -= 1
            self._unexpected()
        exception = None
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in _OPERATORS or exception in _PARENS:
                self._index -= 1
                self._unexpected()
        return License(token, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


def _normalized(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids (or full ``WITH`` forms) per policy list, matched case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalized(self.allowlist))
        object.__setattr__(self, "denylist", _normalized(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalized(self.copyleft_review))

    def classify(self, license_term: License) -> tuple[str, str]:
        """Return the verdict and reason for a single license term."""
        candidates = [str(license_term)]
        if license_term.exception is not None:
            candidates.append(license_term.identifier)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return DENY, f"{candidate} is denylisted"
            if key in self.allowlist:
                return ALLOW, f"{candidate} is allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} is copyleft and requires review"
        return DENY, f"{license_term} is not in the allowlist"


@dataclass(frozen=True)
class Decision:
    """The verdict for an expression and the reasons for the chosen terms."""

    verdict: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Decision:
    """Evaluate an SPDX expression (string or parsed AST) against ``policy``."""
    if isinstance(expression, (License, And, Or)):
        return _evaluate(expression, policy)
    return _evaluate(parse_expression(expression), policy)


def _evaluate(node: Node, policy: LicensePolicy) -> Decision:
    if isinstance(node, License):
        verdict, reason = policy.classify(node)
        return Decision(verdict, (reason,))
    decisions = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(decisions, key=lambda decision: _RANK[decision.verdict])
    worst = max(decisions, key=lambda decision: _RANK[decision.verdict])
    reasons = tuple(reason for decision in decisions for reason in decision.reasons)
    return Decision(worst.verdict, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one inventory component."""

    name: str
    version: str
    expression: str
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(decision.verdict == ALLOW for decision in self.decisions)

    def with_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == verdict)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        expression = component.get("license")
        decision = _evaluate_component_license(expression, policy)
        decisions.append(
            ComponentDecision(
                name=str(component.get("name", "")),
                version=str(component.get("version", "")),
                expression="" if expression is None else str(expression),
                verdict=decision.verdict,
                reasons=decision.reasons,
            )
        )
    return GateReport(tuple(decisions))


def _evaluate_component_license(expression: object, policy: LicensePolicy) -> Decision:
    if expression is None or (isinstance(expression, str) and not expression.strip()):
        return Decision(DENY, ("no license declared",))
    try:
        return evaluate_expression(expression, policy)  # type: ignore[arg-type]
    except LicenseExpressionError as error:
        return Decision(DENY, (f"invalid expression: {error}",))

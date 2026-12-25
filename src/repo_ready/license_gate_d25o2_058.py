"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]
    license    := idstring [ "+" ]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override this.
Operators are case-sensitive, as the SPDX specification requires, so ``and``
or ``XOR`` in operator position is an unknown operator.  Any malformed input
raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is ``deny`` when denylisted,
``review`` when it is a copyleft license that needs review, ``allow`` when
allowlisted and ``deny`` otherwise (unknown licenses fail closed).  A
``WITH`` term is looked up as the full ``license WITH exception`` string
first and falls back to the bare license.  ``OR`` keeps the best option and
``AND`` the worst, with ``allow`` > ``review`` > ``deny``.

:func:`evaluate_inventory` applies the policy to every component and returns
a :class:`GateReport` with one :class:`ComponentDecision` per component.  A
component whose expression cannot be parsed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "Operation",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Higher rank is a better outcome for the component.
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_IDSTRING = r"[A-Za-z0-9.\-]+"
_LICENSE_RE = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?{_IDSTRING}\+?")
_EXCEPTION_RE = re.compile(_IDSTRING)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Operation:
    """An ``AND`` or ``OR`` over two or more operands."""

    operator: str
    operands: tuple[LicenseTerm | Operation, ...]

    def __str__(self) -> str:
        parts = [
            f"({operand})" if isinstance(operand, Operation) else str(operand)
            for operand in self.operands
        ]
        return f" {self.operator} ".join(parts)


Node = LicenseTerm | Operation


@dataclass(frozen=True)
class _Token:
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            break  # only trailing whitespace remains
        group = match.lastgroup
        tokens.append(_Token(match.group(group), match.start(group)))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.text == ")":
                raise LicenseExpressionError(f"unbalanced ')' at position {token.position}")
            raise LicenseExpressionError(
                f"unknown operator {token.text!r} at position {token.position}"
            )
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _accept(self, text: str) -> bool:
        token = self._peek()
        if token is not None and token.text == text:
            self._index += 1
            return True
        return False

    def _expression(self) -> Node:
        return self._binary("OR", self._and_expression)

    def _and_expression(self) -> Node:
        return self._binary("AND", self._term)

    def _binary(self, operator: str, operand: Callable[[], Node]) -> Node:
        operands = [operand()]
        while self._accept(operator):
            operands.append(operand())
        if len(operands) == 1:
            return operands[0]
        return Operation(operator, tuple(operands))

    def _term(self) -> Node:
        token = self._next("a license or '('")
        if token.text == "(":
            node = self._expression()
            closing = self._next("')'")
            if closing.text != ")":
                raise LicenseExpressionError(
                    f"unknown operator {closing.text!r} at position {closing.position}"
                )
            return node
        license_id = self._identifier(token, _LICENSE_RE, "license identifier")
        if not self._accept("WITH"):
            return LicenseTerm(license_id)
        exception = self._identifier(self._next("an exception"), _EXCEPTION_RE, "exception")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: _Token, pattern: re.Pattern[str], kind: str) -> str:
        if token.text in _OPERATORS or token.text in "()":
            raise LicenseExpressionError(
                f"expected {kind} but found {token.text!r} at position {token.position}"
            )
        if not pattern.fullmatch(token.text):
            raise LicenseExpressionError(
                f"invalid {kind} {token.text!r} at position {token.position}"
            )
        return token.text


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(expression).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).lower() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively.

    Entries may be bare licenses (``GPL-2.0-only``) or full ``WITH`` terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide(self, term: LicenseTerm) -> str:
        """Return the decision for a single license term."""
        keys = [str(term).lower()]
        if term.exception is not None:
            keys.append(term.license_id.lower())
        for key in keys:
            if key in self.deny:
                return DENY
            if key in self.copyleft_review:
                return REVIEW
            if key in self.allow:
                return ALLOW
        return DENY


@dataclass(frozen=True)
class Verdict:
    """A decision plus the license terms that determined it."""

    decision: str
    terms: tuple[LicenseTerm, ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Decide an expression (string or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, LicenseTerm):
        return Verdict(policy.decide(node), (node,))
    verdicts = [_evaluate(operand, policy) for operand in node.operands]
    if node.operator == "OR":
        return max(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = min(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
    terms = tuple(term for verdict in verdicts if verdict.decision == worst for term in verdict.terms)
    return Verdict(worst, terms)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


_REASONS = {
    ALLOW: "allowed by",
    REVIEW: "copyleft review required for",
    DENY: "denied or not allowlisted:",
}


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        verdict = evaluate_expression(component.license_expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, f"invalid license expression: {error}")
    terms = ", ".join(str(term) for term in verdict.terms)
    return ComponentDecision(component, verdict.decision, f"{_REASONS[verdict.decision]} {terms}")


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, in input order."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))

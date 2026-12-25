"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed by a recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``). Operators are case-sensitive as required by the SPDX spec, so
anything else between two license terms is rejected as an unknown operator.

Policy evaluation is fail-closed: denylisted or non-allowlisted licenses and
malformed expressions deny a component, and copyleft licenses flagged for
review hold the gate until a human signs off.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicensePolicy",
    "Node",
    "Or",
    "SpdxExpressionError",
    "Verdict",
    "decide_expression",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class SpdxExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    @property
    def key(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = License | And | Or


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise SpdxExpressionError(
                f"unexpected character {match.group('bad')!r}", match.start("bad")
            )
        kind = "paren" if match.group("paren") is not None else "word"
        tokens.append(_Token(kind, match.group(kind), match.start(kind)))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX expression grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" exception_id)?
        primary   := license_id | "(" or_expr ")"
    """

    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0
        self._end = len(expression)

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxExpressionError("empty expression", 0)
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "word" and token.value not in _OPERATORS:
                raise SpdxExpressionError(f"unknown operator {token.value!r}", token.position)
            raise SpdxExpressionError(f"unexpected {token.value!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "word" and token.value == operator:
            self._index += 1
            return True
        return False

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise SpdxExpressionError(f"expected {expected} but expression ended", self._end)
        self._index += 1
        return token

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if not self._accept_operator("WITH"):
            return node
        if not isinstance(node, License):
            token = self._tokens[self._index - 1]
            raise SpdxExpressionError("WITH must follow a single license", token.position)
        exception = self._identifier("exception identifier")
        return License(node.identifier, exception)

    def _primary(self) -> Node:
        token = self._peek()
        if token is not None and token.value == "(":
            self._index += 1
            node = self._or_expr()
            closing = self._next("')'")
            if closing.value != ")":
                raise SpdxExpressionError(f"expected ')' but found {closing.value!r}", closing.position)
            return node
        return License(self._identifier("license identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token.kind != "word" or token.value in _OPERATORS:
            raise SpdxExpressionError(
                f"expected {expected} but found {token.value!r}", token.position
            )
        return token.value


def parse_expression(expression: str) -> Node:
    """Parse an SPDX expression into an AST, raising SpdxExpressionError if malformed."""
    return _Parser(expression).parse()


def evaluate(node: Node, is_acceptable: Callable[[License], bool]) -> bool:
    """Return True if the expression can be satisfied by acceptable license terms."""
    if isinstance(node, License):
        return is_acceptable(node)
    results = (evaluate(operand, is_acceptable) for operand in node.operands)
    return all(results) if isinstance(node, And) else any(results)


class Verdict(Enum):
    """Per-component policy outcome, ordered from best to worst."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


_SEVERITY = {Verdict.ALLOW: 0, Verdict.REVIEW: 1, Verdict.DENY: 2}


@dataclass(frozen=True)
class LicensePolicy:
    """License lists keyed by SPDX id or by ``"<id> WITH <exception>"``.

    A term with an exception is matched by its full key first, so an
    exception-qualified license can be allowed even when its base license
    requires review. Terms in no list are denied (fail-closed).
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def classify(self, term: License) -> tuple[Verdict, str]:
        candidates = (term.key, term.identifier) if term.exception else (term.identifier,)
        for candidate in candidates:
            if candidate in self.denylist:
                return Verdict.DENY, f"{term.key}: denylisted"
            if candidate in self.copyleft_review:
                return Verdict.REVIEW, f"{term.key}: copyleft requires review"
            if candidate in self.allowlist:
                return Verdict.ALLOW, f"{term.key}: allowlisted"
        return Verdict.DENY, f"{term.key}: not allowlisted"


def decide_expression(node: Node, policy: LicensePolicy) -> tuple[Verdict, tuple[str, ...]]:
    """Return the verdict for an expression and the reasons that determined it.

    ``OR`` takes the most permissive alternative; ``AND`` takes the most
    restrictive operand and reports every operand at that level.
    """
    if isinstance(node, License):
        verdict, reason = policy.classify(node)
        return verdict, (reason,)
    results = [decide_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _SEVERITY[result[0]])
    worst = max(results, key=lambda result: _SEVERITY[result[0]])[0]
    reasons = tuple(reason for verdict, rs in results if verdict is worst for reason in rs)
    return worst, reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component and why it was reached."""

    name: str
    license_expression: str
    verdict: Verdict
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Decisions for an inventory; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return all(decision.verdict is Verdict.ALLOW for decision in self.decisions)

    def by_verdict(self, verdict: Verdict) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict is verdict)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component; malformed expressions deny their component."""
    decisions = []
    for component in components:
        try:
            node = parse_expression(component.license_expression)
        except SpdxExpressionError as error:
            verdict, reasons = Verdict.DENY, (f"invalid expression: {error}",)
        else:
            verdict, reasons = decide_expression(node, policy)
        decisions.append(
            ComponentDecision(component.name, component.license_expression, verdict, reasons)
        )
    return GateReport(tuple(decisions))

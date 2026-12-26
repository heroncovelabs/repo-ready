"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are case-sensitive, as required by the SPDX specification.  Any
malformed input (unbalanced parentheses, dangling operators, unknown operators
such as ``XOR`` or lowercase ``and``, stray characters) raises
:class:`LicenseExpressionError`; nothing is ever guessed.

:func:`evaluate_gate` checks a component inventory against a
:class:`LicensePolicy` and returns one :class:`ComponentDecision` per
component.  Each license term is classified as ``deny`` (on the denylist),
``allow`` (on the allowlist), ``review`` (on the copyleft-review list) or
``unknown`` (on no list); list entries match case-insensitively, either as a
bare identifier or as an exact ``"ID WITH EXCEPTION"`` entry.  ``OR`` picks the
best option and ``AND`` the worst, so a component is allowed only when some way
of satisfying its expression uses allowed licenses exclusively.  Unknown licenses, missing licenses and
malformed expressions are denied (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_gate",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-:]*\+?))")

# Term statuses from best to worst; ``unknown`` ranks above ``review`` so that
# an option needing review is preferred over one with an unvetted license.
_STATUS_RANK: dict[str, int] = {"allow": 0, "review": 1, "unknown": 2, "deny": 3}
_DECISION_FOR_STATUS: dict[str, str] = {
    "allow": ALLOW,
    "review": REVIEW,
    "unknown": DENY,
    "deny": DENY,
}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def evaluate(self, accepts: Callable[[LicenseTerm], bool]) -> bool:
        return accepts(self)

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands must be satisfied (``AND``)."""

    operands: tuple[Node, ...]

    def evaluate(self, accepts: Callable[[LicenseTerm], bool]) -> bool:
        return all(operand.evaluate(accepts) for operand in self.operands)

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """Any one operand must be satisfied (``OR``)."""

    operands: tuple[Node, ...]

    def evaluate(self, accepts: Callable[[LicenseTerm], bool]) -> bool:
        return any(operand.evaluate(accepts) for operand in self.operands)

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Node = Union[LicenseTerm, Conjunction, Disjunction]


def _render_operand(node: Node) -> str:
    return str(node) if isinstance(node, LicenseTerm) else f"({node})"


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(expression.rstrip())
    while position < end:
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            offending = expression[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} at offset {position}"
            )
        tokens.append(match.group(match.lastindex))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _term(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(identifier)
        self._advance()
        exception = self._identifier(self._advance(), "exception identifier")
        return LicenseTerm(identifier, exception)

    @staticmethod
    def _identifier(token: str, expected: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(expression)).parse()


def evaluate_expression(expression: str, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied with ``accepted`` licenses.

    Entries of ``accepted`` match case-insensitively, either as a bare
    identifier (accepting it with any exception) or as ``"ID WITH EXCEPTION"``.
    """
    names = {_normalize(name) for name in accepted}
    return parse_expression(expression).evaluate(lambda term: _matches(term, names))


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; the denylist takes precedence over the other lists."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(
            allowlist=frozenset(_normalize(name) for name in allowlist),
            denylist=frozenset(_normalize(name) for name in denylist),
            copyleft_review=frozenset(_normalize(name) for name in copyleft_review),
        )

    def classify(self, term: LicenseTerm) -> str:
        """Classify ``term``; an exact ``ID WITH EXCEPTION`` entry beats a bare ID."""
        for key in (_normalize(str(term)), term.identifier.lower()):
            if key in self.denylist:
                return "deny"
            if key in self.allowlist:
                return "allow"
            if key in self.copyleft_review:
                return "review"
        return "unknown"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    licenses: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        if self.denied:
            return DENY
        if self.needs_review:
            return REVIEW
        return ALLOW

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Decide whether a single component's license expression meets ``policy``."""
    try:
        tree = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, str(expression), DENY, (), f"invalid expression: {error}")

    status, terms = _best_option(tree, policy)
    licenses = tuple(str(term) for term in terms)
    if status == "allow":
        reason = "all selected licenses are allowlisted"
    else:
        offending = ", ".join(str(t) for t in terms if policy.classify(t) == status)
        reason = {
            "review": f"copyleft review required for {offending}",
            "unknown": f"not on allowlist: {offending}",
            "deny": f"denylisted: {offending}",
        }[status]
    return ComponentDecision(name, expression, _DECISION_FOR_STATUS[status], licenses, reason)


def evaluate_gate(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Evaluate an inventory of ``{"name": ..., "license": ...}`` mappings."""
    decisions = []
    for component in components:
        name = str(component.get("name") or "<unnamed>")
        expression = component.get("license")
        if not expression:
            decisions.append(ComponentDecision(name, "", DENY, (), "missing license"))
        else:
            decisions.append(evaluate_component(name, expression, policy))
    return GateReport(tuple(decisions))


def _best_option(node: Node, policy: LicensePolicy) -> tuple[str, tuple[LicenseTerm, ...]]:
    """Return the status and licenses of the best way to satisfy ``node``."""
    if isinstance(node, LicenseTerm):
        return policy.classify(node), (node,)
    options = [_best_option(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(options, key=lambda option: _STATUS_RANK[option[0]])
    worst = max((status for status, _ in options), key=_STATUS_RANK.__getitem__)
    return worst, tuple(term for _, terms in options for term in terms)


def _normalize(name: str) -> str:
    return " ".join(name.split()).lower()


def _matches(term: LicenseTerm, names: set[str]) -> bool:
    return term.identifier.lower() in names or _normalize(str(term)) in names

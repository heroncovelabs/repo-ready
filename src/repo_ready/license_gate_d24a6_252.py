"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license_id [ "WITH" exception_id ]
                | "(" expression ")"

Operators are upper case.  Anything that does not fit the grammar - unbalanced
parentheses, a dangling operator, an unknown operator such as ``&`` or ``XOR``
- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is decided as follows (identifiers
match case-insensitively):

1. ``deny`` if the license, or the full ``"<license> WITH <exception>"`` term,
   is on the denylist;
2. ``allow`` if the full ``WITH`` term is on the allowlist;
3. ``review`` if the license is on the copyleft-review list;
4. ``allow`` if the license is on the allowlist;
5. ``deny`` otherwise (fail-closed: unknown licenses are not accepted).

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one, ordered ``allow`` < ``review`` < ``deny``.

:func:`evaluate_inventory` applies the policy to every component and returns a
:class:`GateReport`.  A component whose expression is malformed is denied.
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
    "Component",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier with an optional ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Operands joined by ``AND``: all of them apply."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: any one of them may be chosen."""

    operands: tuple[Node, ...]


Node = Union[LicenseTerm, Conjunction, Disjunction]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:  # pragma: no cover - the pattern always matches non-space
            raise LicenseExpressionError(f"cannot tokenize at offset {position}")
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unknown operator or character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        return LicenseTerm(license_id, self._identifier(self._advance(), "exception identifier"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(_tokenize(expression)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``"<id> WITH <exception>"`` terms) per policy list."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))


@dataclass(frozen=True)
class Evaluation:
    """The decision for an expression and the reasons behind it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> Evaluation:
    license_key = term.license_id.casefold()
    term_key = str(term).casefold()
    if license_key in policy.denylist or term_key in policy.denylist:
        return Evaluation(DENY, (f"{term}: denylisted",))
    if term.exception is not None and term_key in policy.allowlist:
        return Evaluation(ALLOW, (f"{term}: allowlisted",))
    if license_key in policy.copyleft_review:
        return Evaluation(REVIEW, (f"{term}: copyleft review required",))
    if license_key in policy.allowlist:
        return Evaluation(ALLOW, (f"{term}: allowlisted",))
    return Evaluation(DENY, (f"{term}: not on allowlist",))


def _evaluate_node(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseTerm):
        return _evaluate_term(node, policy)
    evaluations = [_evaluate_node(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(evaluations, key=lambda evaluation: _DECISION_RANK[evaluation.decision])
    decision = max((evaluation.decision for evaluation in evaluations), key=_DECISION_RANK.__getitem__)
    return Evaluation(decision, tuple(reason for evaluation in evaluations for reason in evaluation.reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Decide an SPDX expression against ``policy``; malformed input raises."""
    return _evaluate_node(parse_expression(expression), policy)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((item.decision for item in self.decisions), key=_DECISION_RANK.__getitem__, default=ALLOW)
        return {ALLOW: "pass", REVIEW: "review", DENY: "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; mappings need ``name`` and ``license`` keys."""
    decisions = []
    for component in components:
        if isinstance(component, Mapping):
            component = Component(name=component["name"], license=component["license"])
        try:
            evaluation = evaluate_expression(component.license, policy)
        except LicenseExpressionError as error:
            evaluation = Evaluation(DENY, (f"invalid license expression: {error}",))
        decisions.append(
            ComponentDecision(component.name, component.license, evaluation.decision, evaluation.reasons)
        )
    return GateReport(tuple(decisions))

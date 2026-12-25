"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license ["WITH" exception] | "(" or_expr ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive as required by the SPDX specification; license
identifiers match case-insensitively.  Any malformed input (unbalanced
parentheses, dangling or unknown operators, invalid characters, an empty
expression) raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Every license term gets one of the
:data:`DECISIONS`, checked in precedence order:

- ``deny``: the term is on the denylist;
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is on the allowlist;
- ``deny``: anything else, so unknown licenses fail closed.

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
looked up as the full term first, then as its bare license.  ``AND`` takes
the worst decision of its operands and ``OR`` the best one.  A component
with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseGateReport",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"(?P<token>[()]|[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<invalid>\S)"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """Both operands apply."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression:
    """Either operand may be chosen."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("invalid") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('invalid')!r} at position {match.start()}"
            )
        tokens.append(match.group("token"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _parse_or(self) -> Expression:
        expression = self._parse_and()
        while self._peek() == "OR":
            self._pos += 1
            expression = OrExpression(expression, self._parse_and())
        return expression

    def _parse_and(self) -> Expression:
        expression = self._parse_with()
        while self._peek() == "AND":
            self._pos += 1
            expression = AndExpression(expression, self._parse_with())
        return expression

    def _parse_with(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token == "(":
            expression = self._parse_or()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            return expression
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._pos += 1
        exception = self._identifier(self._next("an exception identifier"), "exception identifier")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(expression: str | Expression, accepted: Collection[str]) -> bool:
    """Return whether *expression* is satisfiable using only *accepted* terms.

    A term matches when its full text (with exception) or its bare license
    identifier is in *accepted*, compared case-insensitively.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {item.casefold() for item in accepted}

    def satisfied(node: Expression) -> bool:
        if isinstance(node, AndExpression):
            return satisfied(node.left) and satisfied(node.right)
        if isinstance(node, OrExpression):
            return satisfied(node.left) or satisfied(node.right)
        return str(node).casefold() in keys or node.license_id.casefold() in keys

    return satisfied(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists used by the gate; identifiers compare case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            values = getattr(self, name)
            object.__setattr__(self, name, frozenset(value.casefold() for value in values))

    def decide_term(self, term: LicenseTerm) -> str:
        """Return the decision for a single license term."""
        for key in (str(term).casefold(), term.license_id.casefold()):
            if key in self.denylist:
                return "deny"
            if key in self.copyleft_review:
                return "review"
            if key in self.allowlist:
                return "allow"
        return "deny"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None
    version: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component."""

    component: Component
    decision: str
    reason: str
    licenses: tuple[str, ...] = ()


@dataclass(frozen=True)
class LicenseGateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """The worst decision across components, ``allow`` when empty."""
        return max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for *node* and the terms that determined it."""
    if isinstance(node, LicenseTerm):
        return policy.decide_term(node), (str(node),)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    left_rank, right_rank = _DECISION_RANK[left[0]], _DECISION_RANK[right[0]]
    if left_rank == right_rank:
        return left[0], left[1] + right[1]
    if isinstance(node, AndExpression):
        return left if left_rank > right_rank else right
    return left if left_rank < right_rank else right


_REASONS: dict[str, str] = {
    "allow": "allowed license",
    "review": "copyleft license requires review",
    "deny": "denied or unlisted license",
}


def _coerce(item: Component | Mapping[str, object]) -> Component:
    if isinstance(item, Component):
        return item
    version = item.get("version")
    license_value = item.get("license")
    return Component(
        name=str(item.get("name", "")),
        license=license_value if isinstance(license_value, str) else None,
        version=None if version is None else str(version),
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]],
    policy: LicensePolicy,
) -> LicenseGateReport:
    """Evaluate every component of an inventory against *policy*."""
    decisions: list[ComponentDecision] = []
    for item in components:
        component = _coerce(item)
        if not component.license or not component.license.strip():
            decisions.append(ComponentDecision(component, "deny", "no license declared"))
            continue
        try:
            tree = parse_expression(component.license)
        except LicenseExpressionError as error:
            decisions.append(
                ComponentDecision(component, "deny", f"malformed license expression: {error}")
            )
            continue
        decision, licenses = _decide(tree, policy)
        reason = f"{_REASONS[decision]}: {', '.join(licenses)}"
        decisions.append(ComponentDecision(component, decision, reason, licenses))
    return LicenseGateReport(tuple(decisions))

"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

Operators are upper-case as required by the SPDX specification; license and
exception identifiers match case-insensitively.  Anything else -- unbalanced
parentheses, dangling or unknown operators, stray characters -- raises
:class:`LicenseExpressionError`.

A :class:`LicensePolicy` assigns each license term one of the
:data:`DECISIONS`: denylisted terms are ``deny``, copyleft-review terms are
``review``, allowlisted terms are ``allow`` and every other term is ``deny``
(fail-closed).  A term with an exception (``GPL-2.0-only WITH
Classpath-exception-2.0``) is looked up as written first and falls back to its
base license.  ``AND`` takes the strictest decision of its operands and ``OR``
the most lenient one.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  Components whose expression is missing or malformed are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_STATUS_BY_DECISION: dict[str, str] = {"allow": "pass", "review": "review", "deny": "fail"}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with an exception (``X WITH Y``)."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[LicenseTerm, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        assert match is not None  # the "bad" group matches any non-space character
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} in {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._position = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._position < len(self._tokens):
            token = self._tokens[self._position]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._expression!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._expression!r}")
        return node

    def _peek(self) -> str | None:
        if self._position < len(self._tokens):
            return self._tokens[self._position]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._expression!r}")
        self._position += 1
        return token

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._peek() == "WITH":
            self._advance()
            if not isinstance(node, LicenseTerm) or node.exception is not None:
                raise LicenseExpressionError(
                    f"WITH must follow a single license in {self._expression!r}"
                )
            node = LicenseTerm(node.license_id, self._expect_identifier("exception"))
        return node

    def _parse_primary(self) -> Node:
        if self._peek() == "(":
            self._advance()
            node = self._parse_or()
            token = self._peek()
            if token is None:
                raise LicenseExpressionError(f"missing ')' in {self._expression!r}")
            if token != ")":
                raise LicenseExpressionError(
                    f"unknown operator {token!r} in {self._expression!r}"
                )
            self._advance()
            return node
        return LicenseTerm(self._expect_identifier("license"))

    def _expect_identifier(self, kind: str) -> str:
        token = self._advance()
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected {kind} identifier, got {token!r} in {self._expression!r}"
            )
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree."""
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX terms.

    Entries are license identifiers or ``"<license> WITH <exception>"``
    terms; matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def decide(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.license_id)
        for candidate in candidates:
            key = candidate.casefold()
            if key in _casefold(self.denied):
                return "deny", f"{candidate} is denylisted"
            if key in _casefold(self.copyleft_review):
                return "review", f"{candidate} requires copyleft review"
            if key in _casefold(self.allowed):
                return "allow", f"{candidate} is allowlisted"
        return "deny", f"{term} is not in the allowlist"


def _casefold(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        decision, reason = policy.decide(node)
        return decision, (reason,)
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    pick = max if isinstance(node, And) else min
    decision = pick(left[0], right[0], key=_DECISION_RANK.__getitem__)
    reasons = tuple(
        reason for branch in (left, right) if branch[0] == decision for reason in branch[1]
    )
    return decision, reasons


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that drove it.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class Component:
    name: str
    version: str = ""
    license: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``pass`` if all components are allowed, ``review`` or ``fail`` otherwise."""
        worst = max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )
        return _STATUS_BY_DECISION[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _to_component(item: Component | Mapping[str, str]) -> Component:
    if isinstance(item, Component):
        return item
    return Component(
        name=str(item.get("name", "")),
        version=str(item.get("version", "")),
        license=str(item.get("license", "")),
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory against ``policy``.

    Components may be :class:`Component` instances or mappings with ``name``,
    ``version`` and ``license`` keys.  Missing or malformed expressions are
    denied rather than raising.
    """
    decisions: list[ComponentDecision] = []
    for item in components:
        component = _to_component(item)
        if not component.license.strip():
            decisions.append(ComponentDecision(component, "deny", ("no license declared",)))
            continue
        try:
            decision, reasons = evaluate_expression(component.license, policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(component, decision, reasons))
    return GateReport(tuple(decisions))

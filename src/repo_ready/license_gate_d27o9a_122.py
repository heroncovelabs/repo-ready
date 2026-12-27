"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``, ``WITH`` tightest)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ["WITH" exception_id]
    primary    := "(" expression ")" | license_id

Operators match in all-uppercase or all-lowercase form.  Anything else -- an
unknown operator such as ``XOR``, an unexpected character, unbalanced
parentheses, a dangling operator -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy`.  Each license term gets a decision:

1. a term with an exception (``X WITH E``) is first matched as a whole, so a
   policy can allow or deny the combination specifically;
2. otherwise the license id decides: denylisted -> ``deny``, allowlisted ->
   ``allow``, listed for copyleft review -> ``review``;
3. any license the policy does not mention is ``deny`` (fail-closed).

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  :func:`evaluate_inventory` applies this to every
component of an inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component; components with a missing or
malformed license expression are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "AndNode",
    "OrNode",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from least to most restrictive.
_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.+:-]*)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    """Conjunction: every operand's license terms apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, OrNode) else str(operand) for operand in self.operands
        )


@dataclass(frozen=True)
class OrNode:
    """Disjunction: any one operand's license terms may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = LicenseNode | AndNode | OrNode


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match.group("bad") is not None:
            column = match.start("bad")
            raise LicenseExpressionError(
                f"unexpected character {stripped[column]!r} at position {column}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')' in license expression")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token in (operator, operator.lower()):
            self._index += 1
            return True
        return False

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, found end of expression")
        if token in "()" or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {what}, found {token!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_with()]
        while self._accept_operator("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._accept_operator("WITH"):
            if not isinstance(node, LicenseNode) or node.exception is not None:
                raise LicenseExpressionError("WITH must follow a single license id")
            node = LicenseNode(node.license_id, self._expect_identifier("exception id"))
        return node

    def _parse_primary(self) -> Node:
        if self._peek() == "(":
            self._index += 1
            node = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')' in license expression")
            self._index += 1
            return node
        return LicenseNode(self._expect_identifier("license id"))


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _normalize(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(item.split()).casefold() for item in ids)


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; ids match case-insensitively and deny wins over allow.

    Entries may be plain license ids (``MIT``) or license-with-exception terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the reason given by its deciding term."""

    decision: str
    reason: str


def _evaluate_license(node: LicenseNode, policy: LicensePolicy) -> Evaluation:
    if node.exception is not None:
        term = str(node).casefold()
        if term in policy.deny:
            return Evaluation(DENY, f"{node} is denylisted")
        if term in policy.allow:
            return Evaluation(ALLOW, f"{node} is allowlisted")
    license_id = node.license_id.casefold()
    if license_id in policy.deny:
        return Evaluation(DENY, f"{node.license_id} is denylisted")
    if license_id in policy.allow:
        return Evaluation(ALLOW, f"{node.license_id} is allowlisted")
    if license_id in policy.copyleft_review:
        return Evaluation(REVIEW, f"{node.license_id} requires copyleft review")
    return Evaluation(DENY, f"{node.license_id} is not covered by the policy")


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, LicenseNode):
        return _evaluate_license(node, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, AndNode) else min
    return pick(results, key=lambda result: _RANK[result.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """Gate decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((item.decision for item in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name``, ``version``, ``license``)."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = str(component.get("license") or "").strip()
        if not expression:
            result = Evaluation(DENY, "no license declared")
        else:
            try:
                result = evaluate_expression(expression, policy)
            except LicenseExpressionError as error:
                result = Evaluation(DENY, f"invalid license expression: {error}")
        decisions.append(ComponentDecision(name, version, expression, result.decision, result.reason))
    return GateReport(tuple(decisions))

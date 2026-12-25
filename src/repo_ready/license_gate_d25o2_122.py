"""Evaluate SPDX license expressions and gate dependency inventories by policy.

Expressions are parsed by a small recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``; parentheses override). Parsing is fail-closed: anything malformed,
including unknown or lower-case operators, raises
:class:`LicenseExpressionError`.

Policy evaluation picks the most permissive branch of every ``OR`` and the most
restrictive operand of every ``AND``. A license that is on neither the
allowlist nor the copyleft-review list is denied, so unknown licenses never
pass silently. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "AndExpr",
    "Component",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "LicenseExpressionError",
    "LicenseId",
    "LicensePolicy",
    "OrExpr",
    "Verdict",
    "WithException",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseId:
    """A single license identifier such as ``MIT`` or ``GPL-2.0-or-later``."""

    spdx_id: str


@dataclass(frozen=True)
class WithException:
    """A license identifier qualified by an exception (``X WITH Y``)."""

    license: LicenseId
    exception: str


@dataclass(frozen=True)
class AndExpr:
    """All operands must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class OrExpr:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = LicenseId | WithException | AndExpr | OrExpr

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.\-:+]*))")


def _tokenize(expression: str) -> list[tuple[str, int]]:
    tokens: list[tuple[str, int]] = []
    pos = 0
    end = len(expression.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(expression, pos)
        if match is None:
            offset = len(expression) - len(expression[pos:].lstrip())
            raise LicenseExpressionError(
                f"unexpected character {expression[offset]!r} at position {offset}"
            )
        token = match.group("paren") or match.group("word")
        tokens.append((token, match.start(match.lastgroup)))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" exception_id)?
        primary   := "(" or_expr ")" | license_id
    """

    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._index < len(self._tokens):
            token, pos = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' at position {pos}")
            self._reject_operator()
        return node

    def _reject_operator(self) -> None:
        token, pos = self._tokens[self._index]
        raise LicenseExpressionError(f"unknown operator {token!r} at position {pos}")

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index][0]
        return None

    def _advance(self) -> tuple[str, int]:
        if self._index >= len(self._tokens):
            raise LicenseExpressionError("unexpected end of expression")
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            _, pos = self._advance()
            if not isinstance(node, LicenseId):
                raise LicenseExpressionError(
                    f"WITH at position {pos} must follow a single license identifier"
                )
            return WithException(node, self._identifier("exception"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            _, pos = self._advance()
            node = self._or_expr()
            if self._peek() is None:
                raise LicenseExpressionError(f"unbalanced '(' at position {pos}")
            if self._peek() != ")":
                self._reject_operator()
            self._advance()
            return node
        return LicenseId(self._identifier("license"))

    def _identifier(self, kind: str) -> str:
        token, pos = self._advance()
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected {kind} identifier at position {pos}, found {token!r}"
            )
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an expression tree."""
    return _Parser(expression).parse()


class Verdict(Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _VERDICT_RANK[self]


_VERDICT_RANK = {Verdict.ALLOW: 0, Verdict.REVIEW: 1, Verdict.DENY: 2}


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; identifiers are matched case-insensitively.

    Attributes:
        allowlist: Licenses that may be used freely.
        denylist: Licenses that are never acceptable; overrides other lists.
        copyleft_review: Copyleft licenses that require manual review.
        allowed_exceptions: ``WITH`` exceptions that clear a copyleft review
            (e.g. ``Classpath-exception-2.0``). Any other exception is denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, frozenset(v.lower() for v in getattr(self, name)))


@dataclass(frozen=True)
class Decision:
    """Outcome of evaluating one expression: verdict, chosen licenses, reasons."""

    verdict: Verdict
    licenses: tuple[str, ...]
    reasons: tuple[str, ...]


def _evaluate_license(spdx_id: str, policy: LicensePolicy) -> Decision:
    key = spdx_id.lower()
    if key in policy.denylist:
        return Decision(Verdict.DENY, (spdx_id,), (f"{spdx_id} is denylisted",))
    if key in policy.copyleft_review:
        return Decision(Verdict.REVIEW, (spdx_id,), (f"{spdx_id} is copyleft and needs review",))
    if key in policy.allowlist:
        return Decision(Verdict.ALLOW, (spdx_id,), (f"{spdx_id} is allowlisted",))
    return Decision(Verdict.DENY, (spdx_id,), (f"{spdx_id} is not on the allowlist",))


def _evaluate_with(node: WithException, policy: LicensePolicy) -> Decision:
    label = f"{node.license.spdx_id} WITH {node.exception}"
    base = _evaluate_license(node.license.spdx_id, policy)
    if node.exception.lower() not in policy.allowed_exceptions:
        return Decision(
            Verdict.DENY, (label,), (*base.reasons, f"exception {node.exception} is not approved")
        )
    if base.verdict is Verdict.REVIEW:
        return Decision(
            Verdict.ALLOW, (label,), (*base.reasons, f"exception {node.exception} clears review")
        )
    return Decision(base.verdict, (label,), base.reasons)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Decision:
    """Evaluate an expression (string or parsed tree) against ``policy``.

    ``OR`` selects the most permissive operand; ``AND`` takes the most
    restrictive operand and combines the licenses of all operands.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, LicenseId):
        return _evaluate_license(node.spdx_id, policy)
    if isinstance(node, WithException):
        return _evaluate_with(node, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpr):
        return min(results, key=lambda d: d.verdict.rank)
    worst = max(results, key=lambda d: d.verdict.rank)
    return Decision(
        worst.verdict,
        tuple(lic for d in results for lic in d.licenses),
        tuple(reason for d in results for reason in d.reasons),
    )


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """Per-component gate result."""

    component: Component
    verdict: Verdict
    licenses: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateReport:
    """Results for a whole inventory.

    The gate passes when no component is denied; components needing review do
    not fail the gate unless ``fail_on_review`` was requested.
    """

    decisions: tuple[ComponentDecision, ...] = field(default=())
    fail_on_review: bool = False

    def by_verdict(self, verdict: Verdict) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict is verdict)

    @property
    def passed(self) -> bool:
        blocking = {Verdict.DENY, Verdict.REVIEW} if self.fail_on_review else {Verdict.DENY}
        return not any(d.verdict in blocking for d in self.decisions)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one component; malformed expressions are denied, not raised."""
    try:
        decision = evaluate_expression(component.license_expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(component, Verdict.DENY, (), (f"invalid license expression: {exc}",))
    return ComponentDecision(component, decision.verdict, decision.licenses, decision.reasons)


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy, *, fail_on_review: bool = False
) -> GateReport:
    """Evaluate every component, returning decisions sorted by component name."""
    decisions = sorted(
        (evaluate_component(c, policy) for c in components),
        key=lambda d: (d.component.name, d.component.version),
    )
    return GateReport(tuple(decisions), fail_on_review)

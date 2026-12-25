"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Anything else -- empty input, unbalanced parentheses, dangling or lowercase
operators, unknown operators such as ``XOR`` or ``&``, ``WITH`` applied to a
parenthesised group -- raises :class:`LicenseExpressionError`.

:class:`LicensePolicy` sorts licenses into ``allow``, ``review`` (copyleft
that needs legal review) and ``deny``.  A denylisted license is always denied,
a copyleft-review license needs review, an allowlisted license is allowed and
any license the policy does not mention is denied (fail-closed).  A ``WITH``
term matches its full ``"<license> WITH <exception>"`` form first and falls
back to the bare license.  ``OR`` lets the consumer pick the best operand and
``AND`` imposes the worst one.

:func:`evaluate_inventory` applies a policy to a list of components and
returns a :class:`GateReport` with one :class:`ComponentDecision` each; a
component with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_LICENSE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """An ``AND`` or ``OR`` combination of two or more operands."""

    operator: str
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        parts = (f"({op})" if isinstance(op, Compound) else str(op) for op in self.operands)
        return f" {self.operator} ".join(parts)


Node = Union[License, Compound]


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _TOKEN_RE.findall(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _binary(self, operator: str, operand) -> Node:
        operands = [operand()]
        while self._peek() == operator:
            self._index += 1
            operands.append(operand())
        return operands[0] if len(operands) == 1 else Compound(operator, tuple(operands))

    def _or_expr(self) -> Node:
        return self._binary("OR", self._and_expr)

    def _and_expr(self) -> Node:
        node = self._binary("AND", self._with_expr)
        token = self._peek()
        if token is not None and token not in ("OR", ")"):
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _with_expr(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._or_expr()
            self._next("')'")  # _and_expr guarantees the only other token is ')'
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return node
        identifier = self._identifier(token, _LICENSE_ID_RE, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception"), _EXCEPTION_ID_RE, "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, pattern: re.Pattern[str], kind: str) -> str:
        if token.upper() in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if not pattern.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


@dataclass(frozen=True)
class Verdict:
    """The decision for an expression and the licenses that determined it."""

    decision: str
    licenses: tuple[str, ...]


def _normalise(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets, matched case-insensitively."""

    allow: frozenset[str]
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allow", _normalise(allow))
        object.__setattr__(self, "deny", _normalise(deny))
        object.__setattr__(self, "review", _normalise(review))

    def classify(self, license: License) -> str:
        """Return the decision for one license term."""
        keys = [str(license).casefold()]
        if license.exception is not None:
            keys.append(license.identifier.casefold())
        for key in keys:
            if key in self.deny:
                return DENY
            if key in self.review:
                return REVIEW
            if key in self.allow:
                return ALLOW
        return DENY

    def evaluate(self, node: Node) -> Verdict:
        """Evaluate a parsed expression: ``OR`` takes the best, ``AND`` the worst."""
        if isinstance(node, License):
            return Verdict(self.classify(node), (str(node),))
        verdicts = [self.evaluate(operand) for operand in node.operands]
        rank = DECISIONS.index
        if node.operator == "OR":
            return min(verdicts, key=lambda verdict: rank(verdict.decision))
        worst = max(verdicts, key=lambda verdict: rank(verdict.decision)).decision
        licenses = tuple(
            name for verdict in verdicts if verdict.decision == worst for name in verdict.licenses
        )
        return Verdict(worst, licenses)


def evaluate_expression(text: str, policy: LicensePolicy) -> Verdict:
    """Parse and evaluate an expression; malformed input raises."""
    return policy.evaluate(parse_expression(text))


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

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
        """``deny`` if any component is denied, else ``review`` if any needs it, else ``allow``."""
        found = {decision.decision for decision in self.decisions}
        return max(found, key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


_REASONS = {ALLOW: "allowed", REVIEW: "copyleft review required", DENY: "denied"}


def _decide(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "missing license expression")
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, f"invalid expression: {error}")
    reason = f"{_REASONS[verdict.decision]}: {', '.join(verdict.licenses)}"
    return ComponentDecision(name, version, expression, verdict.decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide each ``{"name", "version", "license"}`` component against ``policy``."""
    return GateReport(tuple(_decide(component, policy) for component in components))

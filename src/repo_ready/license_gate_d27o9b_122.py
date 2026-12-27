"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := term ( "AND" term )*
    term       := license-id [ "WITH" exception-id ] | "(" expression ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive, as the SPDX specification requires.  Anything
that does not match the grammar (unbalanced parentheses, dangling or unknown
operators such as ``XOR``, stray characters) raises
:class:`LicenseExpressionError`; callers are expected to fail closed.

:func:`evaluate_expression` tells whether an expression can be satisfied by a
set of accepted licenses.  :func:`evaluate_components` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to a
component inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.

License and exception identifiers match case-insensitively.  A license with an
exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is looked up first by
its full form and then by its base license, since an exception only grants
additional permissions.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "Component",
    "ComponentDecision",
    "Compound",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Per-component decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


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
    """An ``AND`` or ``OR`` combination of two or more sub-expressions."""

    operator: str
    operands: tuple[License | Compound, ...]

    def __str__(self) -> str:
        parts = (f"({operand})" if isinstance(operand, Compound) else str(operand) for operand in self.operands)
        return f" {self.operator} ".join(parts)


Expression = License | Compound


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._peek() is not None:
            raise LicenseExpressionError(self._describe_unexpected(self._peek()))
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        return self._parse_binary("OR", self._parse_and)

    def _parse_and(self) -> Expression:
        return self._parse_binary("AND", self._parse_term)

    def _parse_binary(self, operator: str, parse_operand) -> Expression:
        operands = [parse_operand()]
        while self._peek() == operator:
            self._advance()
            operands.append(parse_operand())
        return operands[0] if len(operands) == 1 else Compound(operator, tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        identifier = self._expect_identifier(token)
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._expect_identifier(self._advance()))

    def _expect_identifier(self, token: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        return token

    def _describe_unexpected(self, token: str) -> str:
        if token == ")":
            return "unbalanced ')'"
        if token == "(":
            return "missing operator before '('"
        if token == "WITH":
            return "WITH must follow a single license identifier"
        return f"unknown operator {token!r}"


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _lookup_keys(license_: License) -> tuple[str, ...]:
    base = license_.identifier.casefold()
    if license_.exception is None:
        return (base,)
    return (str(license_).casefold(), base)


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    normalized = set()
    for identifier in identifiers:
        license_ = parse_expression(identifier)
        if not isinstance(license_, License):
            raise LicenseExpressionError(f"policy entry {identifier!r} must be a single license")
        normalized.add(str(license_).casefold())
    return frozenset(normalized)


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    ``OR`` needs any operand to be satisfied, ``AND`` needs all of them.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = _normalize(accepted)

    def satisfied(current: Expression) -> bool:
        if isinstance(current, License):
            return any(key in accepted_keys for key in _lookup_keys(current))
        results = (satisfied(operand) for operand in current.operands)
        return all(results) if current.operator == "AND" else any(results)

    return satisfied(node)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str
    version: str = ""


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers to allow, deny, or route to copyleft review.

    Licenses on none of the lists are denied (fail closed).  A license on
    several lists takes the most restrictive decision.
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        for key in _lookup_keys(license_):
            if key in self.deny:
                return "deny", f"{license_} is on the denylist"
            if key in self.copyleft_review:
                return "review", f"{license_} requires copyleft review"
            if key in self.allow:
                return "allow", f"{license_} is on the allowlist"
        return "deny", f"{license_} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    version: str
    license_expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def outcome(self) -> str:
        """``"fail"`` if any component is denied, ``"review"`` if any needs review, else ``"pass"``."""
        worst = max((_DECISION_RANK[item.decision] for item in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"


def _decide_expression(node: Expression, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, License):
        return policy.decide(node)
    results = [_decide_expression(operand, policy) for operand in node.operands]
    pick = max if node.operator == "AND" else min
    return pick(results, key=lambda result: _DECISION_RANK[result[0]])


def evaluate_components(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component.

    ``OR`` takes the best decision among its options and ``AND`` the worst
    among its parts.  A malformed expression denies the component.
    """
    decisions = []
    for component in components:
        try:
            decision, reason = _decide_expression(parse_expression(component.license_expression), policy)
        except LicenseExpressionError as error:
            decision, reason = "deny", f"malformed license expression: {error}"
        decisions.append(
            ComponentDecision(
                name=component.name,
                version=component.version,
                license_expression=component.license_expression,
                decision=decision,
                reason=reason,
            )
        )
    return GateReport(tuple(decisions))

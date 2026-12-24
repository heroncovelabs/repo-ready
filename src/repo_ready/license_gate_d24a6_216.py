"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := "(" or_expr ")" | license_id ["WITH" exception_id]

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators must be written in upper case; anything else in operator position
(``XOR``, ``and``, ``&``, ...) is rejected.  Every malformed input raises
:class:`LicenseExpressionError` -- nothing is silently accepted.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to dependency records.  Each license term (an id,
optionally ``WITH`` an exception) is decided as:

- ``deny`` when it is on the denylist, or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

A term with an exception is matched first as ``"<id> WITH <exception>"`` and
then by its bare id, so a policy can allow e.g.
``GPL-2.0-only WITH Classpath-exception-2.0`` while still denying
``GPL-2.0-only``.  ``OR`` lets the consumer pick the most favourable option,
``AND`` imposes the least favourable one.  A component with a missing or
malformed expression is denied.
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
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Lower rank is more favourable; OR picks the minimum, AND the maximum.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX expression or unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render_operand(expression: Expression) -> str:
    if isinstance(expression, LicenseTerm):
        return str(expression)
    return f"({expression})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.group("bad") is not None:
            column = match.start("bad") if match else position
            raise LicenseExpressionError(
                f"unexpected character {text[column]!r} at position {column}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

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

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license id")
            return expression
        license_id = self._expect_identifier(token, "license id")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception id")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"exception id {exception!r} cannot end with '+'")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _expect_identifier(token: str, what: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(name: str) -> str:
    return " ".join(name.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Entries are bare ids (``"MIT"``) or ``"<id> WITH <exception>"`` and match
    case-insensitively.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for attribute in ("allow", "deny", "copyleft_review"):
            normalized = frozenset(_normalize(entry) for entry in getattr(self, attribute))
            object.__setattr__(self, attribute, normalized)

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [_normalize(str(term))]
        if term.exception is not None:
            keys.append(_normalize(term.license_id))
        for key in keys:
            if key in self.deny:
                return DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not covered by the policy"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that produced it."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    pick = min if isinstance(expression, OrExpression) else max
    decision = pick((result[0] for result in results), key=_RANK.__getitem__)
    if isinstance(expression, OrExpression):
        # Report only the reason of the first option that achieves the decision.
        return next(result for result in results if result[0] == decision)
    reasons = tuple(reason for result in results if result[0] == decision for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide a single ``{"name", "version"?, "license"}`` record."""
    name = str(component.get("name", "<unnamed>"))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, DENY, ("no license declared",))
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed license expression: {error}",)
        )
    decision, reasons = evaluate_expression(parsed, policy)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component and return a report sorted by name and version."""
    decisions = [evaluate_component(component, policy) for component in components]
    decisions.sort(key=lambda d: (d.name, d.version or ""))
    return GateReport(tuple(decisions))

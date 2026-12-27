"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

so ``AND`` binds tighter than ``OR``, ``WITH`` attaches an exception to a
single license and parentheses group.  Operators are matched case-sensitively
as the specification requires; anything that is not a well-formed expression
-- an unknown operator such as ``XOR`` or ``and``, a stray character, an
unbalanced parenthesis or a dangling operator -- raises
:class:`LicenseExpressionError`.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  A license term is denied when denylisted, needs review when on the
copyleft-review list, is allowed when allowlisted and is denied otherwise
(fail-closed).  A ``WITH`` term is looked up by its full ``"id WITH
exception"`` text first and falls back to its base license.  ``OR`` lets the
consumer pick the least restrictive operand and ``AND`` imposes the most
restrictive one.

:func:`evaluate_inventory` applies a policy to a list of components and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component with a missing or malformed license expression is
denied rather than skipped.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "And",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

_SPACE_RE = re.compile(r"\s*")
_TOKEN_RE = re.compile(r"[()]|[A-Za-z0-9][A-Za-z0-9.:\-]*\+?")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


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
class And:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Expression, ...]


Expression = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = _SPACE_RE.match(text).end()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        tokens.append(match.group())
        position = _SPACE_RE.match(text, match.end()).end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._parse_or()
            closing = self._next()
            if closing is None:
                raise LicenseExpressionError("missing ')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            return expression
        identifier = self._expect_identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        exception = self._expect_identifier(self._next(), "exception identifier after WITH")
        return License(identifier, exception)

    @staticmethod
    def _expect_identifier(token: str | None, what: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {what}, got end of expression")
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


class Decision(enum.IntEnum):
    """Policy outcome, ordered from least to most restrictive."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2

    def __str__(self) -> str:
        return self.name.lower()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(name.casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, license: License) -> tuple[Decision, str]:
        """Return the decision and reason for a single license term."""
        candidates = [str(license)]
        if license.exception is not None:
            candidates.append(license.identifier)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return Decision.DENY, f"{license}: denylisted"
            if key in self.copyleft_review:
                return Decision.REVIEW, f"{license}: copyleft, needs review"
            if key in self.allowlist:
                return Decision.ALLOW, f"{license}: allowlisted"
        return Decision.DENY, f"{license}: not in allowlist"


def evaluate_expression(
    expression: Expression, policy: LicensePolicy
) -> tuple[Decision, tuple[str, ...]]:
    """Evaluate a parsed expression, returning the decision and its reasons."""
    if isinstance(expression, License):
        decision, reason = policy.classify(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(results, key=lambda result: result[0])
    decision = max(result[0] for result in results)
    reasons = tuple(reason for _, operand_reasons in results for reason in operand_reasons)
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: Decision
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = ()

    @property
    def outcome(self) -> Decision:
        """The most restrictive component decision (``ALLOW`` when empty)."""
        return max((item.decision for item in self.decisions), default=Decision.ALLOW)

    @property
    def passed(self) -> bool:
        return self.outcome is Decision.ALLOW

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": str(self.outcome),
            "passed": self.passed,
            "components": [
                {
                    "name": item.name,
                    "version": item.version,
                    "expression": item.expression,
                    "decision": str(item.decision),
                    "reasons": list(item.reasons),
                }
                for item in self.decisions
            ],
        }


def _decide(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    expression = raw if isinstance(raw, str) else ""
    if not expression.strip():
        return ComponentDecision(
            name, version, expression, Decision.DENY, ("missing license expression",)
        )
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, Decision.DENY, (f"malformed expression: {error}",)
        )
    decision, reasons = evaluate_expression(parsed, policy)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) against ``policy``."""
    return GateReport(tuple(_decide(component, policy) for component in components))

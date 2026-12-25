"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

Operators must be upper case.  Anything else that does not fit the grammar
(unknown operators such as ``XOR`` or ``&``, unbalanced parentheses, dangling
operators, empty input) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component of an inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A single license term resolves to:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (unlisted licenses fail closed).

A ``WITH`` term is first looked up as a whole (for example
``GPL-2.0-only WITH Classpath-exception-2.0`` may be allowlisted outright);
otherwise its exception must be in ``allowed_exceptions`` or the term is
denied, and the base license decides.  ``AND`` takes the strictest decision
of its operands and ``OR`` the most lenient one.  A component whose
expression cannot be parsed is denied.  License identifiers match
case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

DECISIONS = ("allow", "review", "deny")
"""Per-component decisions, ordered from most lenient to strictest."""

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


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
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = LicenseTerm | AndExpression | OrExpression


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.rstrip()):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"expected operator, got {token!r}")
        return expression

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _with_expr(self) -> Expression:
        primary = self._primary()
        if self._peek() != "WITH":
            return primary
        self._next()
        if not isinstance(primary, LicenseTerm) or primary.exception is not None:
            raise LicenseExpressionError("WITH must follow a single license identifier")
        return LicenseTerm(primary.license_id, self._identifier("exception"))

    def _primary(self) -> Expression:
        if self._peek() == "(":
            self._next()
            expression = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._next()
            return expression
        return LicenseTerm(self._identifier("license identifier"))

    def _identifier(self, kind: str) -> str:
        token = self._next()
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(_tokenize(text)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license_expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(item.decision == "allow" for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _strictest(results: list[tuple[str, list[str]]]) -> tuple[str, list[str]]:
    worst = max(DECISIONS.index(decision) for decision, _ in results)
    reasons = [r for decision, rs in results if DECISIONS.index(decision) == worst for r in rs]
    return DECISIONS[worst], reasons


def _most_lenient(results: list[tuple[str, list[str]]]) -> tuple[str, list[str]]:
    best = min(DECISIONS.index(decision) for decision, _ in results)
    reasons = next(rs for decision, rs in results if DECISIONS.index(decision) == best)
    return DECISIONS[best], reasons


def _evaluate_identifier(key: str, label: str, policy: LicensePolicy) -> tuple[str, list[str]] | None:
    if key in policy.deny:
        return "deny", [f"{label} is denylisted"]
    if key in policy.copyleft_review:
        return "review", [f"{label} is copyleft and requires review"]
    if key in policy.allow:
        return "allow", [f"{label} is allowlisted"]
    return None


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, list[str]]:
    if term.exception is not None:
        whole = _evaluate_identifier(str(term).casefold(), str(term), policy)
        if whole is not None:
            return whole
        if term.exception.casefold() not in policy.allowed_exceptions:
            return "deny", [f"exception {term.exception} is not allowed"]
    result = _evaluate_identifier(term.license_id.casefold(), term.license_id, policy)
    if result is None:
        return "deny", [f"{term.license_id} is not on the allowlist"]
    return result


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return the decision and its reasons for a parsed expression."""
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, AndExpression):
        return _strictest(results)
    return _most_lenient(results)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of ``components`` against ``policy``."""
    decisions = []
    for component in components:
        try:
            decision, reasons = evaluate_expression(
                parse_expression(component.license_expression), policy
            )
        except LicenseExpressionError as error:
            decision, reasons = "deny", [f"invalid license expression: {error}"]
        decisions.append(
            ComponentDecision(
                name=component.name,
                version=component.version,
                license_expression=component.license_expression,
                decision=decision,
                reasons=tuple(reasons),
            )
        )
    return GateReport(tuple(decisions))

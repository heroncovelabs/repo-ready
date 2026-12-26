"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary [ "WITH" exception-id ]
    primary    := license-id | "(" expression ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``; a
``WITH`` exception may only follow a single license identifier.  Operators are
case-sensitive, as the SPDX specification requires.  Anything that does not
match the grammar (unknown operators, stray characters, unbalanced
parentheses, dangling operators) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
components.  Each license term resolves to a :data:`VERDICTS` value:

- ``deny`` if it is on the denylist, or on no list at all (fail-closed);
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist.

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
looked up by its full text first and then by its license identifier.  When a
term appears on several lists the strictest one wins.  ``AND`` takes the
strictest verdict of its operands and ``OR`` the most lenient one.  A
component whose expression is malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "VERDICTS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpression",
    "evaluate_inventory",
    "parse_expression",
]

#: Verdicts ordered from most lenient to strictest.
VERDICTS: tuple[str, ...] = ("allow", "review", "deny")

_VERDICT_RANK: dict[str, int] = {verdict: rank for rank, verdict in enumerate(VERDICTS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_operand_text(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one of the operands may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_operand_text(operand) for operand in self.operands)


Expression = License | AndExpression | OrExpression


def _operand_text(operand: Expression) -> str:
    if isinstance(operand, License):
        return str(operand)
    return f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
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
        if self._index < len(self._tokens):
            raise LicenseExpressionError(f"unexpected token {self._tokens[self._index]!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        primary = self._parse_primary()
        if self._peek() != "WITH":
            return primary
        if not isinstance(primary, License):
            raise LicenseExpressionError("WITH must follow a single license identifier")
        self._index += 1
        exception = self._next("an exception identifier")
        if exception in _OPERATORS or exception in ("(", ")") or exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return License(primary.identifier, exception)

    def _parse_primary(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token == "(":
            expression = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')', got {self._tokens[self._index - 1]!r}")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        return License(token)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.strip().casefold() for value in values)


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

    def verdict_for(self, license_: License) -> str:
        """Return the verdict for a single license term."""
        for key in (str(license_).casefold(), license_.identifier.casefold()):
            if key in self.denylist:
                return "deny"
            if key in self.copyleft_review:
                return "review"
            if key in self.allowlist:
                return "allow"
        return "deny"

    def evaluate(self, expression: Expression) -> tuple[str, tuple[License, ...]]:
        """Return the verdict of ``expression`` and the license terms behind it.

        For ``OR`` the terms are those of the most lenient alternative; for
        ``AND`` they are the terms of every operand.
        """
        if isinstance(expression, License):
            return self.verdict_for(expression), (expression,)
        results = [self.evaluate(operand) for operand in expression.operands]
        if isinstance(expression, OrExpression):
            return min(results, key=lambda result: _VERDICT_RANK[result[0]])
        verdict = max((result[0] for result in results), key=_VERDICT_RANK.__getitem__)
        return verdict, tuple(term for result in results for term in result[1])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    name: str
    expression: str
    verdict: str
    licenses: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        verdict = max(
            (decision.verdict for decision in self.decisions),
            key=_VERDICT_RANK.__getitem__,
            default="allow",
        )
        return {"allow": "pass", "review": "review", "deny": "fail"}[verdict]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _reason(verdict: str, licenses: tuple[License, ...], policy: LicensePolicy) -> str:
    deciding = [str(term) for term in licenses if policy.verdict_for(term) == verdict]
    names = ", ".join(deciding)
    if verdict == "allow":
        return f"allowed: {names}"
    if verdict == "review":
        return f"copyleft review required: {names}"
    return f"denied (denylisted or not allowlisted): {names}"


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name=component.name,
            expression=component.license,
            verdict="deny",
            licenses=(),
            reason=f"malformed license expression: {error}",
        )
    verdict, licenses = policy.evaluate(expression)
    return ComponentDecision(
        name=component.name,
        expression=component.license,
        verdict=verdict,
        licenses=tuple(str(term) for term in licenses),
        reason=_reason(verdict, licenses, policy),
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, in input order."""
    return GateReport(tuple(_decide(component, policy) for component in components))

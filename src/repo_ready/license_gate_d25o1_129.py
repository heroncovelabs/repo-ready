"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
matched case-sensitively as SPDX requires.  Anything else -- an empty
expression, an unbalanced parenthesis, a dangling operator, an unknown
operator such as ``XOR``, ``&`` or lower-case ``and`` -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license resolves to one of :data:`DECISIONS`:
``deny`` when denylisted, ``review`` when listed for copyleft review,
``allow`` when allowlisted and ``deny`` otherwise, so unlisted licenses fail
closed.  A ``X WITH Y`` term is first looked up as the whole term, so a policy
can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while denying plain
``GPL-2.0-only``; without such an entry the base license decides.  ``OR``
lets the consumer pick the most permissive operand and ``AND`` imposes the
most restrictive one.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Components with a missing or
malformed license expression are denied.  The gate passes only when every
component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Compound",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most permissive to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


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
class Compound:
    """An ``AND`` or ``OR`` over two or more sub-expressions."""

    operator: str
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        parts = (
            f"({operand})" if isinstance(operand, Compound) else str(operand)
            for operand in self.operands
        )
        return f" {self.operator} ".join(parts)


Expression = Union[License, Compound]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        assert match is not None  # the ``bad`` branch matches any non-space
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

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
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _expression(self) -> Expression:
        return self._binary("OR", self._and_expr)

    def _and_expr(self) -> Expression:
        return self._binary("AND", self._primary)

    def _binary(self, operator: str, operand: Callable[[], Expression]) -> Expression:
        operands = [operand()]
        while self._peek() == operator:
            self._next()
            operands.append(operand())
        if len(operands) == 1:
            return operands[0]
        return Compound(operator, tuple(operands))

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._next()
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        return License(identifier, self._identifier(self._next(), "exception"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators are upper-case")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on malformed input."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of SPDX terms (case-insensitive)."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_normalize(allowlist), _normalize(denylist), _normalize(copyleft_review))

    def decide(self, term: str) -> Verdict | None:
        key = term.lower()
        if key in self.denylist:
            return Verdict("deny", f"{term} is denylisted")
        if key in self.copyleft_review:
            return Verdict("review", f"{term} requires copyleft review")
        if key in self.allowlist:
            return Verdict("allow", f"{term} is allowlisted")
        return None


def _normalize(terms: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(term.split()).lower() for term in terms)


@dataclass(frozen=True)
class Verdict:
    """A decision from :data:`DECISIONS` with the reason that produced it."""

    decision: str
    reason: str


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Decide an expression (or its text) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        return _evaluate_license(expression, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    if expression.operator == "OR":
        return min(verdicts, key=_rank)
    return max(verdicts, key=_rank)


def _rank(verdict: Verdict) -> int:
    return DECISIONS.index(verdict.decision)


def _evaluate_license(license: License, policy: LicensePolicy) -> Verdict:
    if license.exception is not None:
        verdict = policy.decide(str(license))
        if verdict is not None:
            return verdict
    verdict = policy.decide(license.identifier)
    if verdict is not None:
        return verdict
    return Verdict("deny", f"{license.identifier} is not allowlisted")


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate result."""

    decisions: tuple[ComponentDecision, ...]

    def with_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        license_text = component.get("license")
        if not isinstance(license_text, str) or not license_text.strip():
            verdict = Verdict("deny", "no license expression declared")
            expression = ""
        else:
            expression = license_text
            try:
                verdict = evaluate_expression(license_text, policy)
            except LicenseExpressionError as error:
                verdict = Verdict("deny", f"malformed license expression: {error}")
        decisions.append(
            ComponentDecision(name, version, expression, verdict.decision, verdict.reason)
        )
    return GateReport(tuple(decisions))

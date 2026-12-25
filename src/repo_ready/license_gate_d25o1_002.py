"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed by a small recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``). Anything the grammar does not recognise raises
:class:`LicenseExpressionError` so callers fail closed.

Grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := license_id | "(" expression ")"

Policy evaluation maps every license term to a :class:`Verdict`. ``AND``
takes the most restrictive verdict of its operands (all terms apply) while
``OR`` takes the most permissive (the consumer may choose). Terms found in no
policy list are denied.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "WithException",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")
_MAX_EXPRESSION_LENGTH = 4096


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single SPDX license identifier, e.g. ``MIT`` or ``GPL-2.0+``."""

    identifier: str

    def __str__(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class WithException:
    """A license combined with an SPDX exception, e.g. ``GPL-2.0 WITH Classpath-exception-2.0``."""

    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(op, Or) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(op) for op in self.operands)


Node = License | WithException | And | Or


def _wrap(node: Node, needs_parens: type) -> str:
    return f"({node})" if isinstance(node, needs_parens) else str(node)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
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

    def parse(self) -> Node:
        node = self._expression()
        trailing = self._peek()
        if trailing == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if trailing is not None:
            raise LicenseExpressionError(f"unknown or misplaced operator {trailing!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._next()
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return WithException(node, self._identifier("exception identifier"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._next()
            node = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        return License(self._identifier("license identifier"))

    def _identifier(self, what: str) -> str:
        token = self._next()
        if token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, found {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {what}, found operator {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Operators must be upper case as the SPDX specification requires; lower
    case or unknown operators raise :class:`LicenseExpressionError`.
    """
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("license expression is empty")
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError("license expression is too long")
    return _Parser(_tokenize(text)).parse()


class Verdict(enum.Enum):
    """Policy outcome, ordered from most to least restrictive."""

    DENY = 0
    REVIEW = 1
    ALLOW = 2


@dataclass(frozen=True)
class LicensePolicy:
    """License policy lists.

    Entries are SPDX identifiers or full ``<license> WITH <exception>`` terms.
    Lookups are case-insensitive. Precedence is denylist, then copyleft
    review, then allowlist; anything else is denied.
    """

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
        return cls(
            allowlist=frozenset(item.lower() for item in allowlist),
            denylist=frozenset(item.lower() for item in denylist),
            copyleft_review=frozenset(item.lower() for item in copyleft_review),
        )

    def classify(self, term: str) -> tuple[Verdict, str] | None:
        key = term.lower()
        if key in self.denylist:
            return Verdict.DENY, f"{term} is denylisted"
        if key in self.copyleft_review:
            return Verdict.REVIEW, f"{term} is copyleft and requires review"
        if key in self.allowlist:
            return Verdict.ALLOW, f"{term} is allowlisted"
        return None


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[Verdict, str]:
    """Return the verdict for a parsed expression and the reason behind it."""
    if isinstance(node, License):
        return policy.classify(node.identifier) or (
            Verdict.DENY,
            f"{node.identifier} is not in any policy list",
        )
    if isinstance(node, WithException):
        # An explicit policy entry for the combined term overrides the base license.
        return policy.classify(str(node)) or evaluate_expression(node.license, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, And):
        return min(results, key=lambda result: result[0].value)
    return max(results, key=lambda result: result[0].value)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for a single component."""

    component: Component
    verdict: Verdict
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory; passes only if all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    def _with_verdict(self, verdict: Verdict) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict is verdict)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with_verdict(Verdict.DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with_verdict(Verdict.REVIEW)

    @property
    def passed(self) -> bool:
        return all(d.verdict is Verdict.ALLOW for d in self.decisions)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component; malformed expressions are denied, never skipped."""
    decisions: list[ComponentDecision] = []
    for component in components:
        try:
            verdict, reason = evaluate_expression(
                parse_expression(component.license_expression), policy
            )
        except LicenseExpressionError as exc:
            verdict, reason = Verdict.DENY, f"invalid license expression: {exc}"
        decisions.append(ComponentDecision(component, verdict, reason))
    return GateReport(tuple(decisions))

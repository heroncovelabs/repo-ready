"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    or_expr   := and_expr ( "OR" and_expr )*
    and_expr  := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" exception )?
    primary   := "(" or_expr ")" | license

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators are matched case-sensitively, as the SPDX
specification recommends, and license identifiers case-insensitively.
Anything else (stray characters, a lowercase or unknown operator, unbalanced
parentheses, a dangling operator) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component of an inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A single license term is
``deny`` if denylisted, ``review`` if it is a copyleft license needing
review, ``allow`` if allowlisted and ``deny`` otherwise (fail-closed).  A
policy entry naming a full ``<license> WITH <exception>`` term takes
precedence over entries naming the bare license.  ``AND`` yields the most
restrictive decision of its operands and ``OR`` the least restrictive one.
Malformed expressions are denied, never skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<bad>\S))")

_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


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
class Conjunction:
    """``left AND right``: every operand must be acceptable."""

    left: Node
    right: Node


@dataclass(frozen=True)
class Disjunction:
    """``left OR right``: one acceptable operand suffices."""

    left: Node
    right: Node


Node = License | Conjunction | Disjunction


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression.rstrip()):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._pos += 1
            node = Disjunction(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._pos += 1
            node = Conjunction(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._pos += 1
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            node = License(node.identifier, self._identifier("license exception"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._pos += 1
            node = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        return License(self._identifier("license identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be uppercase")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid identifier {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str) or not expression.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(expression)).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are bare identifiers or ``<license> WITH <exception>`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, term: License) -> Verdict:
        """Return the verdict for a single license term."""
        for key in (str(term), term.identifier):
            folded = key.casefold()
            if folded in self.denylist:
                return Verdict(DENY, (f"{key} is denylisted",))
            if folded in self.copyleft_review:
                return Verdict(REVIEW, (f"{key} is copyleft and requires review",))
            if folded in self.allowlist:
                return Verdict(ALLOW, (f"{key} is allowlisted",))
        return Verdict(DENY, (f"{term} is not covered by the policy",))


@dataclass(frozen=True)
class Verdict:
    """A decision together with the reasons that determined it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, License):
        return policy.decide(node)
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if isinstance(node, Disjunction):
        return min(left, right, key=lambda verdict: _RANK[verdict.decision])
    worst = max(_RANK[left.decision], _RANK[right.decision])
    reasons = tuple(
        reason for verdict in (left, right) if _RANK[verdict.decision] == worst for reason in verdict.reasons
    )
    return Verdict(DECISIONS[worst], reasons)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Evaluate an SPDX expression (text or parsed tree) against ``policy``."""
    node = expression if isinstance(expression, Node) else parse_expression(expression)
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        decisions = {item.decision for item in self.decisions}
        if DENY in decisions:
            return "fail"
        if REVIEW in decisions:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> GateReport:
    """Evaluate a ``{component name: SPDX expression}`` inventory, sorted by name."""
    decisions = []
    for name in sorted(inventory):
        expression = inventory[name]
        try:
            verdict = evaluate_expression(expression, policy)
        except LicenseExpressionError as exc:
            verdict = Verdict(DENY, (f"malformed license expression: {exc}",))
        decisions.append(ComponentDecision(name, str(expression), verdict.decision, verdict.reasons))
    return GateReport(tuple(decisions))

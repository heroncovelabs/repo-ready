"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser for the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

so ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are
case-sensitive (upper case only); license identifiers match case-insensitively.
Anything malformed -- unbalanced parentheses, a dangling or unknown operator,
stray characters -- raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks each component of a dependency inventory
against a :class:`LicensePolicy` and returns a :class:`GateReport` holding one
:class:`ComponentDecision` per component.  Every license term is decided as
:data:`ALLOW`, :data:`REVIEW` (copyleft that needs a human) or :data:`DENY`:

- a full ``license WITH exception`` term listed in the denylist or allowlist is
  decided by that entry, so an exception can lift a copyleft license;
- otherwise the base license is denied if denylisted, sent to review if on the
  copyleft-review list, allowed if allowlisted, and denied if unknown.

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  A component whose expression does not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers that are allowed, denied or need copyleft review.

    Entries may be bare identifiers (``"MIT"``) or full exception terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in entries))

    def decide(self, license_id: str, exception: str | None = None) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license term."""
        if exception is not None:
            full = _normalize(f"{license_id} WITH {exception}")
            if full in self.denylist:
                return DENY, f"{license_id} WITH {exception} is denylisted"
            if full in self.allowlist:
                return ALLOW, f"{license_id} WITH {exception} is allowlisted"
        key = _normalize(license_id)
        if key in self.denylist:
            return DENY, f"{license_id} is denylisted"
        if key in self.copyleft_review:
            return REVIEW, f"{license_id} is copyleft and needs review"
        if key in self.allowlist:
            return ALLOW, f"{license_id} is allowlisted"
        return DENY, f"{license_id} is not covered by the policy"


class LicenseNode:
    """Base class of parsed SPDX expression nodes."""

    def evaluate(self, policy: LicensePolicy) -> tuple[str, str]:
        """Return ``(decision, reason)`` for this node under ``policy``."""
        raise NotImplementedError

    def licenses(self) -> tuple[str, ...]:
        """Return the license identifiers referenced, in order of appearance."""
        raise NotImplementedError


@dataclass(frozen=True)
class LicenseTerm(LicenseNode):
    license_id: str
    exception: str | None = None

    def evaluate(self, policy: LicensePolicy) -> tuple[str, str]:
        return policy.decide(self.license_id, self.exception)

    def licenses(self) -> tuple[str, ...]:
        return (self.license_id,)

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression(LicenseNode):
    left: LicenseNode
    right: LicenseNode

    def evaluate(self, policy: LicensePolicy) -> tuple[str, str]:
        # Every operand applies, so the most restrictive decision wins.
        return max(self.left.evaluate(policy), self.right.evaluate(policy), key=_rank)

    def licenses(self) -> tuple[str, ...]:
        return self.left.licenses() + self.right.licenses()

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression(LicenseNode):
    left: LicenseNode
    right: LicenseNode

    def evaluate(self, policy: LicensePolicy) -> tuple[str, str]:
        # Any operand may be chosen, so the least restrictive decision wins.
        return min(self.left.evaluate(policy), self.right.evaluate(policy), key=_rank)

    def licenses(self) -> tuple[str, ...]:
        return self.left.licenses() + self.right.licenses()

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """The most restrictive component decision, or ``allow`` if empty."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def parse_expression(expression: str) -> LicenseNode:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(expression)).parse()


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    decisions = []
    for component in components:
        try:
            decision, reason = parse_expression(component.license_expression).evaluate(policy)
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        decisions.append(ComponentDecision(component, decision, reason))
    return GateReport(tuple(decisions))


def _normalize(license_text: str) -> str:
    return " ".join(license_text.split()).casefold()


def _rank(result: tuple[str, str]) -> int:
    return _RANK[result[0]]


def _tokenize(expression: str) -> list[str]:
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(expression).__name__}")
    tokens = []
    position = 0
    end = len(expression.rstrip())
    while position < end:
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            offending = expression[position:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {offending!r} at offset {position}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> LicenseNode:
        node = self._expression()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}: expected AND, OR or WITH")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _expression(self) -> LicenseNode:
        node = self._and_expression()
        while self._peek() == "OR":
            self._next()
            node = OrExpression(node, self._and_expression())
        return node

    def _and_expression(self) -> LicenseNode:
        node = self._term()
        while self._peek() == "AND":
            self._next()
            node = AndExpression(node, self._term())
        return node

    def _term(self) -> LicenseNode:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._next()
        exception = self._identifier(self._next(), "exception identifier after WITH")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str | None, expected: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, found end of expression")
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token

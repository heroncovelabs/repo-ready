"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed by a recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``)::

    or_expr    := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := LICENSE ["WITH" EXCEPTION] | "(" or_expr ")"

Anything outside that grammar -- unbalanced parentheses, dangling or
lowercase operators, stray symbols such as ``/`` or ``&`` -- raises
:class:`LicenseExpressionError`; the gate never guesses.

Each component in an inventory is judged against a :class:`LicensePolicy`.
An expression is expanded into its alternatives (``OR`` branches, each a set
of licenses that must all be honoured) and the most favourable alternative
decides the component:

* ``deny``   -- a license is denylisted, unknown to the policy, or the
  expression is missing/malformed (fail-closed);
* ``review`` -- every license is acceptable but one is copyleft and needs a
  human review;
* ``allow``  -- every license is allowlisted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import product

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN = re.compile(r"(?P<space>\s+)|(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>.)")
_IDENTIFIER = re.compile(r"[A-Za-z0-9.-]+\+?|(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception:
            return f"{self.identifier} WITH {self.exception}"
        return self.identifier


@dataclass(frozen=True)
class And:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(expression):
        if match.lastgroup == "bad":
            raise LicenseExpressionError(f"unexpected character {match.group()!r} at offset {match.start()}")
        if match.lastgroup != "space":
            tokens.append(match.group())
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._index < len(self._tokens):
            raise LicenseExpressionError(f"unexpected token {self._tokens[self._index]!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._take()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._take()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._take()
        if token == "(":
            node = self._or_expr()
            if self._take() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license identifier")
        exception = None
        if self._peek() == "WITH":
            self._take()
            exception = self._identifier(self._take(), "exception identifier")
        return License(identifier, exception)

    def _identifier(self, token: str, expected: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be uppercase")
        if not _IDENTIFIER.fullmatch(token):
            raise LicenseExpressionError(f"invalid {expected} {token!r}")
        following = self._peek()
        if following is not None and following != ")" and following not in _OPERATORS:
            if following.upper() in _OPERATORS:
                raise LicenseExpressionError(f"unknown operator {following!r}; operators must be uppercase")
            raise LicenseExpressionError(f"expected operator after {token!r}, found {following!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST, raising on malformed input."""
    return _Parser(expression).parse()


def alternatives(node: Node) -> list[frozenset[License]]:
    """Expand an expression into the license sets that each satisfy it."""
    if isinstance(node, License):
        return [frozenset({node})]
    if isinstance(node, Or):
        return alternatives(node.left) + alternatives(node.right)
    return [left | right for left, right in product(alternatives(node.left), alternatives(node.right))]


def satisfies(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether the expression can be honoured using only ``accepted`` licenses.

    A ``WITH`` term is satisfied when either its full form (``X WITH Y``) or
    its bare license identifier is accepted. Matching is case-insensitive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {item.casefold() for item in accepted}
    return any(
        all(str(term).casefold() in keys or term.identifier.casefold() in keys for term in option)
        for option in alternatives(node)
    )


def _fold(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; entries are SPDX ids or full ``X WITH Y`` terms (case-insensitive)."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _fold(self.allowlist))
        object.__setattr__(self, "denylist", _fold(self.denylist))
        object.__setattr__(self, "copyleft_review", _fold(self.copyleft_review))

    def judge(self, term: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        full, bare = str(term).casefold(), term.identifier.casefold()
        if full in self.denylist or bare in self.denylist:
            return DENY, f"{term} is denylisted"
        if full in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        if full in self.copyleft_review or bare in self.copyleft_review:
            return REVIEW, f"{term} is copyleft and requires review"
        if bare in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not in the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    component: str
    expression: str | None
    decision: str
    reasons: tuple[str, ...]
    selected: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """Worst decision across components: ``deny`` fails the gate."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status != DENY

    def by_decision(self, decision: str) -> list[str]:
        return [d.component for d in self.decisions if d.decision == decision]


def evaluate_component(name: str, expression: str | None, policy: LicensePolicy) -> ComponentDecision:
    """Decide a single component, choosing its most favourable license alternative."""
    if not expression or not expression.strip():
        return ComponentDecision(name, expression, DENY, ("no license expression declared",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, DENY, (f"invalid license expression: {error}",))

    candidates = []
    for option in alternatives(node):
        terms = sorted(option, key=str)
        verdicts = [policy.judge(term) for term in terms]
        decision = max((verdict for verdict, _ in verdicts), key=_RANK.__getitem__)
        reasons = tuple(reason for verdict, reason in verdicts if verdict == decision)
        candidates.append(ComponentDecision(name, expression, decision, reasons, tuple(map(str, terms))))
    return min(candidates, key=lambda candidate: _RANK[candidate.decision])


def evaluate_inventory(inventory: Mapping[str, str | None], policy: LicensePolicy) -> GateReport:
    """Evaluate every ``component -> SPDX expression`` entry against ``policy``."""
    return GateReport(
        tuple(evaluate_component(name, expression, policy) for name, expression in sorted(inventory.items()))
    )

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser for this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license ["WITH" exception] | "(" expression ")"

Operators are case-sensitive, as the SPDX specification requires.  Anything
the grammar does not accept (unbalanced parentheses, dangling or lowercase
operators, unknown operators such as ``XOR``, stray characters) raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate` checks whether an expression is satisfiable with a set of
accepted licenses.  :func:`evaluate_inventory` applies a :class:`LicensePolicy`
to a component inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is classified as

- ``deny``: listed in the denylist, not listed anywhere (fail-closed), or the
  component expression is missing or malformed;
- ``review``: listed in the copyleft-review list;
- ``allow``: listed in the allowlist.

``OR`` takes the best decision of its operands and ``AND`` the worst.  A term
with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is first
looked up as a whole, then by its base license.  The gate passes only when
every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<other>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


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
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace is left
            break
        if match.group("other") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('other')!r} at position {match.start('other')}"
            )
        word = match.group("word")
        if word is not None and word not in _OPERATORS and word.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {word!r} must be uppercase")
        tokens.append(match.group("paren") or word)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            closing = self._next()
            if closing is None:
                raise LicenseExpressionError("missing ')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        exception = self._identifier(self._next(), "exception identifier after 'WITH'")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str | None, expected: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    tokens = _tokenize(expression)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).lower() for identifier in identifiers)


def evaluate(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* is satisfiable using only *accepted* licenses.

    A term with an exception is accepted when either the whole term or its
    base license is accepted.  Matching is case-insensitive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = _normalize(accepted)

    def satisfied(current: Node) -> bool:
        if isinstance(current, And):
            return satisfied(current.left) and satisfied(current.right)
        if isinstance(current, Or):
            return satisfied(current.left) or satisfied(current.right)
        return any(key in accepted_keys for key in _lookup_keys(current))

    return satisfied(node)


def _lookup_keys(term: License) -> tuple[str, ...]:
    base = term.identifier.lower()
    if term.exception is None:
        return (base,)
    return (str(term).lower(), base)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; identifiers match case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        for key in _lookup_keys(term):
            if key in self.denylist:
                return "deny", f"{term} is denylisted"
            if key in self.allowlist:
                return "allow", f"{term} is allowlisted"
            if key in self.copyleft_review:
                return "review", f"{term} requires copyleft review"
        return "deny", f"{term} is not in the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    if left[0] == right[0]:
        if isinstance(node, Or):
            return left
        return left[0], left[1] + right[1]
    pick_worse = isinstance(node, And)
    worse_is_left = _DECISION_RANK[left[0]] > _DECISION_RANK[right[0]]
    return left if worse_is_left == pick_worse else right


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Apply *policy* to components given as mappings with ``name`` and ``license``.

    Missing or malformed expressions are denied rather than raised so that one
    bad component cannot hide the decisions for the rest of the inventory.
    """
    decisions: list[ComponentDecision] = []
    for component in components:
        name = component.get("name", "")
        expression = (component.get("license") or "").strip()
        if not expression:
            decisions.append(ComponentDecision(name, expression, "deny", ("no license declared",)))
            continue
        try:
            node = parse_expression(expression)
        except LicenseExpressionError as error:
            reason = f"malformed license expression: {error}"
            decisions.append(ComponentDecision(name, expression, "deny", (reason,)))
            continue
        decision, reasons = _decide(node, policy)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))

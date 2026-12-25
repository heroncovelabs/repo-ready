"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``, then
``OR``, and parentheses group.  Operators are case-sensitive, as in the SPDX
specification.  Anything that is not a well-formed expression -- an empty
string, an unbalanced parenthesis, a dangling operator, an unexpected
character or an unknown operator such as ``XOR`` or lower-case ``and`` --
raises :class:`LicenseExpressionError`; the parser never guesses.

:func:`satisfies` evaluates an expression against a set of acceptable
license identifiers: ``OR`` needs one acceptable operand and ``AND`` needs
all of them.

:func:`evaluate_inventory` gates a component inventory against a
:class:`LicensePolicy`.  Each license in an expression gets a decision:

- ``deny`` when it is on the denylist;
- ``allow`` when it is on the allowlist;
- ``review`` when it is on the copyleft-review list;
- ``deny`` otherwise, because unlisted licenses fail closed.

A ``LICENSE WITH EXCEPTION`` term is first looked up by its full text (so a
policy can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while denying
plain ``GPL-2.0-only``) and then by its license identifier.  ``OR`` picks the
most permissive operand and ``AND`` the most restrictive one, ordered
``allow < review < deny``.  Components with a missing or malformed license
expression are denied, with the parse error as the reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-:]+\+?")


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
class And:
    """Conjunction: every operand applies."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may pick any operand."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        expression := and_term ("OR" and_term)*
        and_term   := primary ("AND" primary)*
        primary    := "(" expression ")" | identifier ["WITH" identifier]
    """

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

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_term()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_term())
        return node

    def _and_term(self) -> Node:
        node = self._primary()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._next()
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        exception = self._identifier(self._next(), "exception identifier")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"exception {exception!r} cannot use '+'")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, what: str) -> str:
        if token in _OPERATORS or token in ("(", ")") or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return _Parser(tokens).parse()


def satisfies(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be met using only ``accepted`` licenses.

    A ``WITH`` term is accepted when either its full text or its license
    identifier is accepted.  Matching is case-insensitive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {item.casefold() for item in accepted}

    def walk(current: Node) -> bool:
        if isinstance(current, License):
            return str(current).casefold() in keys or current.identifier.casefold() in keys
        if isinstance(current, And):
            return walk(current.left) and walk(current.right)
        return walk(current.left) or walk(current.right)

    return walk(node)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers.

    Entries may be plain identifiers or full ``LICENSE WITH EXCEPTION`` terms
    and match case-insensitively.  The denylist wins over the other lists.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> LicensePolicy:
        def normalize(items: Iterable[str]) -> frozenset[str]:
            return frozenset(item.casefold() for item in items)

        return cls(normalize(allow), normalize(deny), normalize(review))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        for key in (str(term).casefold(), term.identifier.casefold()):
            if key in self.deny:
                return DENY, f"{term} is on the denylist"
            if key in self.allow:
                return ALLOW, f"{term} is on the allowlist"
            if key in self.review:
                return REVIEW, f"{term} requires copyleft review"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(item.decision == ALLOW for item in self.decisions)

    @property
    def status(self) -> str:
        """The most restrictive decision across all components."""
        return max((item.decision for item in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    if isinstance(node, And):
        worst = max(_SEVERITY[left[0]], _SEVERITY[right[0]])
        chosen = [side for side in (left, right) if _SEVERITY[side[0]] == worst]
        return chosen[0][0], tuple(reason for side in chosen for reason in side[1])
    return min(left, right, key=lambda side: _SEVERITY[side[0]])


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Gate each component's ``license`` expression against ``policy``.

    Components are mappings with a ``name``, an optional ``version`` and a
    ``license`` SPDX expression.  Decisions keep the inventory order.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        try:
            decision, reasons = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(
            ComponentDecision(name, version, str(expression or ""), decision, reasons)
        )
    return GateReport(tuple(decisions))

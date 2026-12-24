"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``; operators are
case-insensitive)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

Anything outside the grammar -- unbalanced parentheses, a dangling operator,
an unknown operator such as ``XOR`` or ``&&``, an invalid identifier -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` (allowlist,
denylist and copyleft-review list) to every component of an inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  Each license term is decided ``allow``, ``review`` or ``deny``:
the denylist wins over the review list, which wins over the allowlist, and an
unlisted license is denied.  ``OR`` takes the most permissive operand, ``AND``
the most restrictive one.  A component whose expression is missing or
malformed is denied, so the gate fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:([()])|([^\s()]+))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9.-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Two or more operands joined by ``AND`` or ``OR``."""

    operator: str
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        parts = [f"({operand})" if isinstance(operand, Conjunction) else str(operand) for operand in self.operands]
        return f" {self.operator} ".join(parts)


Node = License | Conjunction


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "word"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        paren, word = match.groups()
        start = match.start(1) if paren else match.start(2)
        if paren:
            tokens.append(_Token(paren, paren, start))
        elif word.upper() in _OPERATORS:
            tokens.append(_Token("operator", word.upper(), start))
        else:
            tokens.append(_Token("word", word, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._expression!r}")
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.text == operator:
            self._index += 1
            return True
        return False

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "word":
            return LicenseExpressionError(f"unknown operator {token.text!r} at position {token.position}")
        return LicenseExpressionError(f"unexpected {token.text!r} at position {token.position}")

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Conjunction("OR", tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else Conjunction("AND", tuple(operands))

    def _parse_primary(self) -> Node:
        token = self._advance()
        if token.kind == "(":
            node = self._parse_or()
            closing = self._advance()
            if closing.kind != ")":
                raise self._unexpected(closing)
            return node
        if token.kind != "word":
            raise self._unexpected(token)
        if not _LICENSE_ID_RE.fullmatch(token.text):
            raise LicenseExpressionError(f"invalid license identifier {token.text!r} at position {token.position}")
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._advance()
            if exception_token.kind != "word":
                raise self._unexpected(exception_token)
            if not _EXCEPTION_ID_RE.fullmatch(exception_token.text):
                raise LicenseExpressionError(
                    f"invalid exception identifier {exception_token.text!r} at position {exception_token.position}"
                )
            exception = exception_token.text
        return License(token.text, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


def evaluate_expression(expression: str | Node, is_acceptable: Callable[[License], bool]) -> bool:
    """Return whether *expression* is satisfied when each license term is judged by *is_acceptable*."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return is_acceptable(node)
    results = (evaluate_expression(operand, is_acceptable) for operand in node.operands)
    return all(results) if node.operator == "AND" else any(results)


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.strip().casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists matched case-insensitively against terms such as ``MIT`` or ``X WITH Y``.

    A term with an exception is looked up as written first (so
    ``GPL-2.0-only WITH Classpath-exception-2.0`` may be allowlisted on its
    own), then by its bare license identifier.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_normalize(allow), _normalize(deny), _normalize(copyleft_review))

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term).casefold()]
        if term.exception is not None:
            candidates.append(term.identifier.casefold())
        for candidate in candidates:
            if candidate in self.deny:
                return "deny", f"{term} is denylisted"
            if candidate in self.copyleft_review:
                return "review", f"{term} is copyleft and requires review"
            if candidate in self.allow:
                return "allow", f"{term} is allowlisted"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    component: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_DECISION_RANK[d.decision] for d in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def summary(self) -> dict[str, int]:
        counts = {decision: 0 for decision in DECISIONS}
        for item in self.decisions:
            counts[item.decision] += 1
        return counts


def _decide_node(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, License):
        return policy.decide(node)
    results = [_decide_node(operand, policy) for operand in node.operands]
    pick = min if node.operator == "OR" else max
    # min/max return the first of equally ranked operands, keeping reasons deterministic.
    return pick(results, key=lambda result: _DECISION_RANK[result[0]])


def evaluate_inventory(inventory: Mapping[str, str | None], policy: LicensePolicy) -> GateReport:
    """Decide every ``component -> SPDX expression`` entry of *inventory* against *policy*."""
    decisions = []
    for component, expression in sorted(inventory.items()):
        if not expression or not expression.strip():
            decision, reason = "deny", "no license declared"
        else:
            try:
                decision, reason = _decide_node(parse_expression(expression), policy)
            except LicenseExpressionError as error:
                decision, reason = "deny", f"malformed license expression: {error}"
        decisions.append(ComponentDecision(component, expression or "", decision, reason))
    return GateReport(tuple(decisions))

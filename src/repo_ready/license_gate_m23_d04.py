"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ["WITH" exception-id]
    primary    := license-id | "(" expression ")"

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``, and
parentheses group.  Operators are matched case-sensitively in all upper or all
lower case, as the SPDX specification requires.  Anything else -- an empty
expression, unbalanced parentheses, a dangling operator, an unexpected
character or a word in operator position such as ``XOR`` -- raises
:class:`LicenseExpressionError`; nothing malformed is ever silently accepted.

:func:`evaluate` decides whether an expression is satisfiable given a
predicate over its license terms (``AND`` needs every operand, ``OR`` any).

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each.
Every license term is judged on its own:

- ``deny`` when it is on the denylist, or on no list at all (fail closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

The denylist wins over the other lists.  A term with an exception
(``GPL-2.0-only WITH Classpath-exception-2.0``) is first looked up as the
whole term, then by its license id alone.  ``OR`` lets the consumer pick the
most permissive option and ``AND`` imposes the most restrictive one.  A
component with a missing or malformed expression is denied.  The gate
``status`` is ``fail`` when any component is denied, ``review`` when any needs
copyleft review, and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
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
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = {"AND", "and", "OR", "or", "WITH", "with"}
_TOKEN = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand suffices."""

    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(text.rstrip()):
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

    def _next(self) -> str | None:
        token = self._peek()
        self._pos += 1
        return token

    def _accept(self, operator: str) -> bool:
        if self._peek() in (operator, operator.lower()):
            self._pos += 1
            return True
        return False

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if not self._accept("WITH"):
            return node
        if not isinstance(node, License):
            raise LicenseExpressionError("WITH must follow a single license id")
        exception = self._next()
        if exception is None or exception in ("(", ")") or exception in _OPERATORS:
            raise LicenseExpressionError(f"expected exception id after WITH, got {exception!r}")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"exception id {exception!r} cannot end with '+'")
        return License(node.id, exception)

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return node
        if token is None or token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected license id, got {token!r}")
        return License(token)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def evaluate(node: Node, accepts: Callable[[License], bool]) -> bool:
    """Return whether ``node`` is satisfied when each term is judged by ``accepts``."""
    if isinstance(node, License):
        return accepts(node)
    if isinstance(node, And):
        return all(evaluate(operand, accepts) for operand in node.operands)
    return any(evaluate(operand, accepts) for operand in node.operands)


def _keys(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids (or ``id WITH exception`` terms) per list, matched case-insensitively."""

    allow: frozenset[str]
    deny: frozenset[str]
    copyleft_review: frozenset[str]

    @classmethod
    def build(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_keys(allow), _keys(deny), _keys(copyleft_review))

    def judge(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term).casefold()]
        if term.exception is not None:
            candidates.append(term.id.casefold())
        for key in candidates:
            if key in self.deny:
                return DENY, f"{term} is on the denylist"
        for key in candidates:
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{term} is allowed"
        return DENY, f"{term} is not on any policy list"


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        found = {item.decision for item in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _judge(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, License):
        return policy.judge(node)
    results = [_judge(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(results, key=lambda result: _RANK[result[0]])


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide each component's ``license`` expression against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = component.get("version")
        expression = component.get("license")
        if expression is None or (isinstance(expression, str) and not expression.strip()):
            decision, reason = DENY, "no license declared"
        else:
            try:
                decision, reason = _judge(parse_expression(expression), policy)
            except LicenseExpressionError as error:
                decision, reason = DENY, f"malformed license expression: {error}"
        decisions.append(
            ComponentDecision(
                name=name,
                version=None if version is None else str(version),
                expression=None if expression is None else str(expression),
                decision=decision,
                reason=reason,
            )
        )
    return GateReport(tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar (lowest to highest precedence)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception_id)?
    primary   := license_id | "(" or_expr ")"

Operators must be upper case.  Anything the grammar does not accept, such as
a lower-case or unknown operator (``MIT XOR BSD-3-Clause``), unbalanced
parentheses or a stray character, raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component's expression against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A license resolves to one of
:data:`DECISIONS`:

- ``deny``: on the denylist, not on any list, or carrying an exception the
  policy does not allow (fail-closed);
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist.

``OR`` takes the most favourable option and ``AND`` the least favourable
one.  A component whose expression is missing or malformed is denied.
Identifiers match case-insensitively; a ``WITH`` term may also be listed in
full (``GPL-2.0-only WITH Classpath-exception-2.0``) to override its base
license.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)|(?P<bad>\S))"
)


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
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


def _render(node: Node, parenthesize: type) -> str:
    text = str(node)
    return f"({text})" if isinstance(node, parenthesize) else text


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(expression.rstrip())
    while position < end:
        match = _TOKEN_RE.match(expression, position)
        assert match is not None  # ``bad`` matches any non-space character
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        if token is not None:
            self._index += 1
        return token

    def _or_expr(self) -> Node:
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
            node = License(node.identifier, self._identifier("license exception"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._next()
            node = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return node
        return License(self._identifier("license identifier"))

    def _identifier(self, what: str) -> str:
        token = self._next()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, found end of expression")
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {what}, found {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be upper case")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(expression)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers are compared case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def classify(self, key: str) -> str | None:
        """Return the listed decision for ``key``; the denylist wins."""
        folded = key.casefold()
        if folded in self.denylist:
            return "deny"
        if folded in self.copyleft_review:
            return "review"
        if folded in self.allowlist:
            return "allow"
        return None


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...]


_LIST_REASONS = {
    "deny": "on denylist",
    "review": "requires copyleft review",
    "allow": "on allowlist",
}


def _evaluate_license(node: License, policy: LicensePolicy) -> Evaluation:
    full = policy.classify(str(node))
    if node.exception is not None and full is not None:
        return Evaluation(full, (f"{node}: {_LIST_REASONS[full]}",))
    if node.exception is not None and node.exception.casefold() not in policy.allowed_exceptions:
        return Evaluation("deny", (f"{node}: exception {node.exception} not allowed",))
    decision = policy.classify(node.identifier)
    if decision is None:
        return Evaluation("deny", (f"{node}: not on any policy list",))
    return Evaluation(decision, (f"{node}: {_LIST_REASONS[decision]}",))


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an expression (text or parsed) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _RANK[result.decision])
    worst = max(results, key=lambda result: _RANK[result.decision])
    return Evaluation(worst.decision, tuple(r for result in results for r in result.reasons))


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if any(item.decision == "deny" for item in self.decisions):
            return "fail"
        if any(item.decision == "review" for item in self.decisions):
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", "deny", ("missing license expression",))
    try:
        result = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, "deny", (f"invalid expression: {error}",))
    return ComponentDecision(name, version, expression, result.decision, result.reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate components (mappings with ``name``, ``version``, ``license``)."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))

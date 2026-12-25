"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser using the SPDX grammar
precedence: ``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``; parentheses group. Malformed expressions and unknown operators raise
``LicenseExpressionError`` subclasses (fail-closed).

Only the Python standard library is used. No network access is performed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

__all__ = [
    "AndExpr",
    "Component",
    "ComponentDecision",
    "DEFAULT_ALLOWLIST",
    "DEFAULT_COPYLEFT",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpr",
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "WithException",
    "classify_license",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

DEFAULT_ALLOWLIST: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause")

DEFAULT_COPYLEFT: tuple[str, ...] = (
    "GPL-2.0",
    "GPL-3.0",
    "LGPL-2.1",
    "LGPL-3.0",
    "AGPL-3.0",
    "MPL-2.0",
    "EPL-2.0",
)

MAX_NESTING_DEPTH = 64

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")
_OPERATOR_WORDS = {"AND": "AND", "OR": "OR", "WITH": "WITH"}
_RESERVED_WORDS = frozenset({"and", "or", "with", "not", "xor", "nand", "nor"})
_OPERATOR_SYMBOL_CHARS = frozenset("&|!^~")

# Leaf status ranks: AND takes the minimum, OR takes the maximum.
_DENY, _REVIEW, _ALLOW = 0, 1, 2
_RANK_NAMES = {_DENY: "deny", _REVIEW: "review", _ALLOW: "allow"}


class LicenseExpressionError(ValueError):
    """Base error for invalid SPDX license expressions."""


class SPDXSyntaxError(LicenseExpressionError):
    """The expression is malformed (bad grammar, unbalanced parentheses, ...)."""


class UnknownOperatorError(LicenseExpressionError):
    """The expression uses an operator that SPDX does not define."""


@dataclass(frozen=True)
class License:
    """A simple license identifier, e.g. ``MIT`` or ``GPL-2.0+``."""

    spdx_id: str
    or_later: bool = False


@dataclass(frozen=True)
class WithException:
    """A license with an exception, e.g. ``GPL-2.0 WITH Classpath-exception-2.0``."""

    license: License
    exception: str


@dataclass(frozen=True)
class AndExpr:
    left: Node
    right: Node


@dataclass(frozen=True)
class OrExpr:
    left: Node
    right: Node


Node = License | WithException | AndExpr | OrExpr


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "OP", or "WORD"
    value: str


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for word in re.findall(r"\(|\)|[^\s()]+", text):
        if word in ("(", ")"):
            tokens.append(_Token(word, word))
        elif word in _OPERATOR_WORDS:
            tokens.append(_Token("OP", _OPERATOR_WORDS[word]))
        elif _ID_RE.fullmatch(word):
            if word.lower() in _RESERVED_WORDS:
                raise UnknownOperatorError(f"unknown or lowercase operator: {word!r}")
            tokens.append(_Token("WORD", word))
        elif word[0] in _OPERATOR_SYMBOL_CHARS:
            raise UnknownOperatorError(f"unknown operator: {word!r}")
        else:
            raise SPDXSyntaxError(f"invalid token in license expression: {word!r}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise SPDXSyntaxError("unexpected end of license expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or()
        if self._peek() is not None:
            raise SPDXSyntaxError(f"unexpected token: {self._peek().value!r}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while (token := self._peek()) is not None and token.kind == "OP" and token.value == "OR":
            self._next()
            node = OrExpr(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while (token := self._peek()) is not None and token.kind == "OP" and token.value == "AND":
            self._next()
            node = AndExpr(node, self._with())
        return node

    def _with(self) -> Node:
        grouped = self._peek() is not None and self._peek().kind == "("
        node = self._atom()
        token = self._peek()
        if token is not None and token.kind == "OP" and token.value == "WITH":
            if grouped or not isinstance(node, License):
                raise SPDXSyntaxError("WITH may only follow a simple license identifier")
            self._next()
            exc = self._next()
            if exc.kind != "WORD" or exc.value.endswith("+"):
                raise SPDXSyntaxError(f"invalid exception identifier: {exc.value!r}")
            node = WithException(node, exc.value)
        return node

    def _atom(self) -> Node:
        token = self._next()
        if token.kind == "(":
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise SPDXSyntaxError("license expression nested too deeply")
            node = self._or()
            closing = self._next()
            if closing.kind != ")":
                raise SPDXSyntaxError(f"expected ')' but found {closing.value!r}")
            self._depth -= 1
            return node
        if token.kind == "WORD":
            if token.value.endswith("+"):
                base = token.value[:-1]
                if not base:
                    raise SPDXSyntaxError("'+' must follow a license identifier")
                return License(base, or_later=True)
            return License(token.value)
        raise SPDXSyntaxError(f"expected license identifier or '(' but found {token.value!r}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises SPDXSyntaxError for malformed input and UnknownOperatorError for
    operators SPDX does not define (including lowercase ``and``/``or``/``with``).
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise SPDXSyntaxError("empty license expression")
    return _Parser(tokens).parse()


def evaluate(node: Node, leaf_rank: Callable[[License], int]) -> int:
    """Evaluate an AST: AND yields the minimum of its operands, OR the maximum.

    ``leaf_rank`` scores each simple license. A WITH expression is scored by
    its underlying license.
    """
    if isinstance(node, License):
        return leaf_rank(node)
    if isinstance(node, WithException):
        return leaf_rank(node.license)
    if isinstance(node, AndExpr):
        return min(evaluate(node.left, leaf_rank), evaluate(node.right, leaf_rank))
    if isinstance(node, OrExpr):
        return max(evaluate(node.left, leaf_rank), evaluate(node.right, leaf_rank))
    raise LicenseExpressionError(f"unknown expression node: {node!r}")


def _leaves(node: Node) -> list[License]:
    if isinstance(node, License):
        return [node]
    if isinstance(node, WithException):
        return [node.license]
    return _leaves(node.left) + _leaves(node.right)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets (matched case-insensitively)."""

    allowlist: tuple[str, ...] = DEFAULT_ALLOWLIST
    denylist: tuple[str, ...] = ()
    copyleft: tuple[str, ...] = DEFAULT_COPYLEFT


def classify_license(spdx_id: str, policy: LicensePolicy) -> int:
    """Return the rank of one simple license: deny, review, or allow.

    Order: denylist (deny) > copyleft (review) > allowlist (allow) > unlisted (deny).
    """
    key = spdx_id.casefold()
    if key in {x.casefold() for x in policy.denylist}:
        return _DENY
    if key in {x.casefold() for x in policy.copyleft}:
        return _REVIEW
    if key in {x.casefold() for x in policy.allowlist}:
        return _ALLOW
    return _DENY


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression (None if undeclared)."""

    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    status: str  # "allow", "review", or "deny"
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.status == "allow" for d in self.decisions)

    @property
    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.status != "allow")


def evaluate_component(component: Component, policy: LicensePolicy | None = None) -> ComponentDecision:
    """Decide one component. Malformed expressions raise LicenseExpressionError."""
    policy = policy or LicensePolicy()
    expression = component.license
    if expression is None or not expression.strip():
        return ComponentDecision(component.name, None, "deny", "no license declared")
    node = parse_expression(expression)
    leaves = _leaves(node)
    rank = evaluate(node, lambda lic: classify_license(lic.spdx_id, policy))
    details = ", ".join(
        f"{lic.spdx_id}={_RANK_NAMES[classify_license(lic.spdx_id, policy)]}" for lic in leaves
    )
    return ComponentDecision(component.name, expression, _RANK_NAMES[rank], details)


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy | None = None
) -> GateReport:
    """Decide every component. Any malformed expression aborts with an error (fail-closed)."""
    policy = policy or LicensePolicy()
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

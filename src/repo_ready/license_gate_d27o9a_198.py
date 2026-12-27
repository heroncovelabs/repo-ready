"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression (``MIT``, ``Apache-2.0 OR (GPL-2.0-only WITH Classpath-exception-2.0)``)
into a tree using a recursive-descent parser.  Grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception-id )?
    primary    := license-id [ "+" ] | "(" expression ")"

``AND`` binds tighter than ``OR``; ``WITH`` applies only to a simple license id.
Operators are upper-case, as in SPDX.  Malformed expressions raise
:class:`LicenseSyntaxError`; unknown or mis-cased operator words raise
:class:`UnknownOperatorError`.  Both derive from :class:`LicenseExpressionError`
and the gate fails closed on them.

:func:`evaluate_expression` folds a boolean predicate over the tree (AND = all,
OR = any), and :func:`rank_expression` folds a severity rank (AND = most
restrictive, OR = least restrictive, as SPDX consumers choose).

:func:`evaluate_inventory` applies a :class:`LicensePolicy` (allowlist,
denylist and copyleft-review) to component records and returns one
:class:`ComponentDecision` per component.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TypeVar

__all__ = [
    "COPYLEFT_FAMILIES",
    "VERDICTS",
    "AndNode",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "LicenseSyntaxError",
    "OrNode",
    "UnknownOperatorError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
    "rank_expression",
]

VERDICTS: tuple[str, ...] = ("allow", "review", "deny")
COPYLEFT_FAMILIES: frozenset[str] = frozenset(
    {"gpl", "lgpl", "agpl", "mpl", "epl", "eupl", "cddl", "sspl"}
)
_OPERATORS = ("AND", "OR", "WITH")
_UNKNOWN_IDS = frozenset({"noassertion", "none"})

_WORD = re.compile(r"[A-Za-z0-9.\-:+]+")
_IDENT = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?"
    r"(?:LicenseRef-[A-Za-z0-9.\-]+|(?!LicenseRef-)[A-Za-z0-9][A-Za-z0-9.\-]*\+?)"
)

T = TypeVar("T")


class LicenseExpressionError(ValueError):
    """Base class for every SPDX expression error raised by this module."""


class LicenseSyntaxError(LicenseExpressionError):
    """The expression is malformed (bad token, unbalanced parens, dangling operator)."""


class UnknownOperatorError(LicenseExpressionError):
    """A word appears where an operator is expected, or an operator is mis-cased."""


@dataclass(frozen=True)
class LicenseNode:
    """A license id, optionally qualified by ``WITH`` exception id."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = LicenseNode | AndNode | OrNode


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if ch.isspace():
            pos += 1
        elif ch == "(":
            tokens.append(("LPAREN", ch))
            pos += 1
        elif ch == ")":
            tokens.append(("RPAREN", ch))
            pos += 1
        else:
            match = _WORD.match(text, pos)
            if match is None:
                raise LicenseSyntaxError(f"unexpected character {ch!r} at position {pos}")
            word = match.group()
            pos = match.end()
            if word in _OPERATORS:
                tokens.append((word, word))
            elif word.upper() in _OPERATORS:
                raise UnknownOperatorError(f"unknown operator {word!r}; operators must be upper-case")
            elif _IDENT.fullmatch(word):
                tokens.append(("ID", word))
            else:
                raise LicenseSyntaxError(f"invalid license identifier {word!r}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek_kind(self) -> str | None:
        return self._tokens[self._pos][0] if self._pos < len(self._tokens) else None

    def _take(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseSyntaxError("empty license expression")
        node = self._or()
        kind = self._peek_kind()
        if kind is not None:
            if kind == "ID":
                raise UnknownOperatorError(f"unknown operator {self._tokens[self._pos][1]!r}")
            raise LicenseSyntaxError(f"unexpected token {self._tokens[self._pos][1]!r}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek_kind() == "OR":
            self._take()
            node = OrNode(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek_kind() == "AND":
            self._take()
            node = AndNode(node, self._with())
        return node

    def _with(self) -> Node:
        if self._peek_kind() == "LPAREN":
            node = self._primary()
            if self._peek_kind() == "WITH":
                raise LicenseSyntaxError("WITH may only follow a simple license id")
            return node
        node = self._primary()
        if self._peek_kind() == "WITH":
            self._take()
            if self._peek_kind() != "ID":
                raise LicenseSyntaxError("WITH must be followed by an exception id")
            _, exception = self._take()
            if not isinstance(node, LicenseNode):  # pragma: no cover - primary guards this
                raise LicenseSyntaxError("WITH may only follow a simple license id")
            return LicenseNode(node.identifier, exception)
        return node

    def _primary(self) -> Node:
        kind = self._peek_kind()
        if kind == "LPAREN":
            self._take()
            node = self._or()
            if self._peek_kind() != "RPAREN":
                raise LicenseSyntaxError("unbalanced parentheses: missing ')'")
            self._take()
            return node
        if kind == "ID":
            _, identifier = self._take()
            return LicenseNode(identifier)
        if kind is None:
            raise LicenseSyntaxError("unexpected end of expression")
        raise LicenseSyntaxError(f"unexpected token {self._tokens[self._pos][1]!r}")


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseSyntaxError` or :class:`UnknownOperatorError`.
    """
    if not isinstance(expression, str):
        raise LicenseSyntaxError("license expression must be a string")
    return _Parser(_tokenize(expression)).parse()


def _fold(
    node: Node,
    leaf: Callable[[LicenseNode], T],
    and_op: Callable[[T, T], T],
    or_op: Callable[[T, T], T],
) -> T:
    if isinstance(node, LicenseNode):
        return leaf(node)
    if isinstance(node, AndNode):
        return and_op(_fold(node.left, leaf, and_op, or_op), _fold(node.right, leaf, and_op, or_op))
    return or_op(_fold(node.left, leaf, and_op, or_op), _fold(node.right, leaf, and_op, or_op))


def evaluate_expression(
    expression: str, allowed: Callable[[str, str | None], bool]
) -> bool:
    """Return whether the expression is satisfied: AND needs all, OR needs any.

    ``allowed(license_id, exception_id)`` is called once per leaf.
    """
    node = parse_expression(expression)
    return _fold(
        node,
        lambda leaf: bool(allowed(leaf.identifier, leaf.exception)),
        lambda a, b: a and b,
        lambda a, b: a or b,
    )


def rank_expression(expression: str, rank: Callable[[LicenseNode], int]) -> int:
    """Fold a severity rank over the expression: AND takes the max, OR the min."""
    node = parse_expression(expression)
    return _fold(node, rank, max, min)


@dataclass(frozen=True)
class LicensePolicy:
    """Dependency license policy.

    ``allowlist`` of ``None`` means every license not denied is acceptable.
    ``copyleft_review`` flags copyleft families (GPL, LGPL, AGPL, ...) for review.
    Comparisons are case-insensitive.
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    copyleft_review: bool = True

    def rank(self, leaf: LicenseNode) -> int:
        lid = leaf.identifier.lower()
        base = lid.rstrip("+")
        denied = {d.lower() for d in self.denylist}
        if lid in denied or base in denied or base in _UNKNOWN_IDS:
            return VERDICTS.index("deny")
        if self.allowlist is not None:
            allowed = {a.lower() for a in self.allowlist}
            if lid not in allowed and base not in allowed:
                return VERDICTS.index("deny")
        if self.copyleft_review and base.split("-")[0] in COPYLEFT_FAMILIES:
            return VERDICTS.index("review")
        return VERDICTS.index("allow")


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    verdict: str
    passed: bool
    reason: str


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component. Malformed expressions raise :class:`LicenseExpressionError`."""
    name = str(component.get("name", ""))
    version = component.get("version")
    version_str = None if version is None else str(version)
    raw = component.get("license")
    if raw is None or not str(raw).strip():
        return ComponentDecision(name, version_str, None, "deny", False, "no license declared")
    expression = str(raw).strip()
    verdict = VERDICTS[rank_expression(expression, policy.rank)]
    reasons = {
        "allow": "license satisfies policy",
        "review": "copyleft license requires review",
        "deny": "license violates policy",
    }
    return ComponentDecision(
        name, version_str, expression, verdict, verdict == "allow", reasons[verdict]
    )


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> list[ComponentDecision]:
    """Return one decision per component, in input order."""
    return [evaluate_component(component, policy) for component in components]


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """True only if every decision passed (fail-closed; empty inventory passes)."""
    return all(decision.passed for decision in decisions)

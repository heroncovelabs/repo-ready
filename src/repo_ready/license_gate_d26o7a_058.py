"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the grammar::

    expr        := and_expr ( "OR" and_expr )*
    and_expr    := with_expr ( "AND" with_expr )*
    with_expr   := atom ( "WITH" exception-id )?
    atom        := license-id | "(" expr ")"

``AND`` binds tighter than ``OR``; parentheses group.  Operators are matched
case-insensitively.  Any malformed text, unknown operator or excessive nesting
raises :class:`LicenseExpressionError`.

Policy decisions are made per license leaf:

1. If the whole ``"<id> WITH <exception>"`` pair is named in a list, that list
   decides.
2. Otherwise the bare license id decides.
3. A license on the denylist, or on no list at all, is ``deny``; a license on
   the review list is ``review``; a license on the allowlist is ``allow``.
   When several lists match, the denylist wins.

Leaves are combined with SPDX semantics on the ordering
``allow < review < deny``: ``OR`` keeps the best (least restrictive) option and
``AND`` keeps the worst.  Identifiers are compared case-insensitively.

A component whose license is missing or malformed is denied with a reason, and
the remaining components are still judged.  :func:`gate_passes` passes only when
every component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "License",
    "And",
    "Or",
    "Node",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "parse_license_expression",
    "decide_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
    "gate_passes",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

MAX_DEPTH = 64

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-+:]*)
    """,
    re.VERBOSE,
)


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or excess nesting."""


@dataclass(frozen=True)
class License:
    """A simple license id, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    children: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    children: tuple["Node", ...]


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "op", "word"
    value: str


def _tokenize(text: str) -> list[_Token]:
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, not {type(text).__name__}"
        )
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        pos = match.end()
        kind = match.lastgroup
        if kind == "ws":
            continue
        value = match.group()
        if kind == "word" and value.upper() in ("AND", "OR", "WITH"):
            tokens.append(_Token("op", value.upper()))
        else:
            tokens.append(_Token(kind or "word", value))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr(0)
        leftover = self._peek()
        if leftover is not None:
            raise self._unexpected(leftover)
        return node

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "op":
            detail = f"unexpected operator {token.value!r}"
        elif token.kind == "rparen":
            detail = "unbalanced ')'"
        elif token.kind == "lparen":
            detail = "unexpected '('"
        else:
            detail = (
                f"unexpected token {token.value!r} "
                "(unknown operator or missing operator)"
            )
        return LicenseExpressionError(f"{detail} in {self._text!r}")

    def _expr(self, depth: int) -> Node:
        children = [self._and_expr(depth)]
        while (tok := self._peek()) is not None and tok == _Token("op", "OR"):
            self._advance()
            children.append(self._and_expr(depth))
        return children[0] if len(children) == 1 else Or(tuple(children))

    def _and_expr(self, depth: int) -> Node:
        children = [self._with_expr(depth)]
        while (tok := self._peek()) is not None and tok == _Token("op", "AND"):
            self._advance()
            children.append(self._with_expr(depth))
        return children[0] if len(children) == 1 else And(tuple(children))

    def _with_expr(self, depth: int) -> Node:
        atom = self._atom(depth)
        if isinstance(atom, License) and (tok := self._peek()) is not None and tok == _Token("op", "WITH"):
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "word":
                raise LicenseExpressionError(
                    f"WITH must be followed by an exception id in {self._text!r}"
                )
            self._advance()
            return License(atom.identifier, exc.value)
        return atom

    def _atom(self, depth: int) -> Node:
        if depth >= MAX_DEPTH:
            raise LicenseExpressionError(
                f"license expression nested deeper than {MAX_DEPTH} levels"
            )
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                f"unexpected end of license expression {self._text!r}"
            )
        if token.kind == "lparen":
            self._advance()
            inner = self._expr(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != "rparen":
                raise LicenseExpressionError(
                    f"missing ')' in {self._text!r}"
                )
            self._advance()
            return inner
        if token.kind == "word":
            self._advance()
            return License(token.value)
        raise self._unexpected(token)


def parse_license_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any malformed input.
    """
    return _Parser(_tokenize(text), text).parse()


def _norm(value: str) -> str:
    return " ".join(value.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license ids.

    Entries may be bare ids (``MIT``) or whole ``"<id> WITH <exception>"``
    pairs.  Matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in denied))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in review))

    def decide_key(self, key: str) -> str | None:
        """Decision named by the lists for an exact key, or None if unnamed."""
        key = _norm(key)
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def decide_license(self, leaf: License) -> tuple[str, str]:
        """Return ``(decision, key)`` for a single license leaf."""
        if leaf.exception is not None:
            pair = f"{leaf.identifier} WITH {leaf.exception}"
            decided = self.decide_key(pair)
            if decided is not None:
                return decided, _norm(pair)
        key = _norm(leaf.identifier)
        decided = self.decide_key(key)
        return (decided if decided is not None else DENY), key


def _decide_node(node: Node, policy: LicensePolicy, leaves: list[str]) -> str:
    if isinstance(node, License):
        decision, key = policy.decide_license(node)
        leaves.append(f"{key}={decision}")
        return decision
    decisions = [_decide_node(child, policy, leaves) for child in node.children]
    if isinstance(node, Or):
        return min(decisions, key=_RANK.__getitem__)
    return max(decisions, key=_RANK.__getitem__)


def decide_expression(node: Node, policy: LicensePolicy) -> str:
    """Return ``allow``, ``review`` or ``deny`` for a parsed expression."""
    return _decide_node(node, policy, [])


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    decision: str
    leaves: tuple[str, ...]


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and judge an SPDX expression; raises on malformed input."""
    node = parse_license_expression(text)
    leaves: list[str] = []
    decision = _decide_node(node, policy, leaves)
    return ExpressionDecision(text, decision, tuple(leaves))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reason: str


def _field(component: Any, key: str) -> Any:
    if isinstance(component, Mapping):
        return component.get(key)
    return getattr(component, key, None)


def evaluate_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component record; never raises for bad license data."""
    name = _field(component, "name")
    name = name if isinstance(name, str) and name else "<unnamed>"
    version = _field(component, "version")
    version = version if isinstance(version, str) else None
    lic = _field(component, "license")

    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(name, version, lic, DENY, "missing license")
    try:
        result = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, lic, DENY, f"malformed license: {exc}"
        )
    reason = f"{result.expression!r} -> {result.decision} ({', '.join(result.leaves)})"
    return ComponentDecision(name, version, lic, result.decision, reason)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def violations(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def evaluate_inventory(
    components: Sequence[Any], policy: LicensePolicy
) -> tuple[ComponentDecision, ...]:
    """Judge every component, sorted by name then version."""
    decisions = [evaluate_component(c, policy) for c in components]
    decisions.sort(key=lambda d: (d.name, d.version or ""))
    return tuple(decisions)


def gate_passes(components: Sequence[Any], policy: LicensePolicy) -> GateResult:
    """Gate an inventory: passes only if every component is ``allow``."""
    decisions = evaluate_inventory(components, policy)
    return GateResult(
        passed=all(d.decision == ALLOW for d in decisions),
        decisions=decisions,
    )

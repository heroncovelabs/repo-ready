"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Parsing: :func:`parse_license_expression` turns an SPDX expression such as
``(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0`` into an
AST using a recursive-descent parser.  Grammar (``AND`` binds tighter than
``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception-id )?
    primary    := "(" expression ")" | license-id "+"?

Malformed expressions raise :class:`LicenseExpressionSyntaxError`; an
operator-like word that is not one of ``AND``, ``OR``, ``WITH`` (including
lower-case spellings) raises the subclass :class:`UnknownOperatorError`.
Both are fail-closed: nothing is guessed.

Evaluation: :class:`LicensePolicy` holds three lists (allowed, denied and
copyleft review).  Each license leaf is decided first:

- a ``LICENSE WITH EXCEPTION`` pair is looked up as a whole; only when no list
  names the whole does the base license alone decide;
- on several lists the denylist wins over review, and review wins over allow;
- a license on no list at all is denied.

Operators then combine the decisions: ``OR`` takes the best part and ``AND``
the worst, with ``allow > review > deny``.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to a component inventory.  Each
component gets its own :class:`ComponentDecision`.  A component whose license
is missing, not a string or malformed is denied with a reason, and the other
components are still judged.  The inventory passes only when every component
is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseExpressionSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "Node",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "ComponentDecision",
    "InventoryReport",
    "parse_license_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}
_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:_\-]*\+?")
_WORD_RE = re.compile(r"[^\s()]+")


class LicenseExpressionError(ValueError):
    """Base class for license expression errors."""


class LicenseExpressionSyntaxError(LicenseExpressionError):
    """The expression is malformed and cannot be parsed."""


class UnknownOperatorError(LicenseExpressionSyntaxError):
    """The expression uses an operator that is not AND, OR or WITH."""


@dataclass(frozen=True)
class License:
    """A license leaf, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def whole(self) -> str:
        """The normalised ``LICENSE WITH EXCEPTION`` text, or the identifier."""
        if self.exception is None:
            return self.identifier.upper()
        return f"{self.identifier} WITH {self.exception}".upper()


@dataclass(frozen=True)
class And:
    children: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    children: tuple["Node", ...]


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH", "ID"
    text: str


def _tokenize(text: str) -> list[_Token]:
    if not isinstance(text, str):
        raise LicenseExpressionSyntaxError("license expression must be a string")
    tokens: list[_Token] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(_Token(ch, ch))
            i += 1
        else:
            match = _WORD_RE.match(text, i)
            assert match is not None  # ch is neither whitespace nor a paren
            word = match.group(0)
            i = match.end()
            if word in _OPERATORS:
                tokens.append(_Token(word, word))
            elif word.upper() in _OPERATORS:
                raise UnknownOperatorError(
                    f"operator {word!r} must be written in upper case"
                )
            elif _ID_RE.fullmatch(word):
                tokens.append(_Token("ID", word))
            else:
                raise UnknownOperatorError(
                    f"unknown operator or invalid license identifier {word!r}"
                )
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionSyntaxError(
                f"unexpected end of expression {self._source!r}"
            )
        self._pos += 1
        return tok

    def _expect(self, kind: str) -> _Token:
        tok = self._next()
        if tok.kind == "ID":
            raise UnknownOperatorError(
                f"unknown operator {tok.text!r} in {self._source!r}"
            )
        if tok.kind != kind:
            raise LicenseExpressionSyntaxError(
                f"expected {kind!r} but found {tok.text!r} in {self._source!r}"
            )
        return tok

    def parse(self) -> Node:
        node = self._expression()
        tok = self._peek()
        if tok is not None and tok.kind == "ID":
            raise UnknownOperatorError(
                f"unknown operator {tok.text!r} in {self._source!r}"
            )
        if tok is not None:
            raise LicenseExpressionSyntaxError(
                f"unexpected token {tok.text!r} in {self._source!r}"
            )
        return node

    def _expression(self) -> Node:
        children = [self._and_expr()]
        while self._peek() is not None and self._peek().kind == "OR":
            self._next()
            children.append(self._and_expr())
        return children[0] if len(children) == 1 else Or(tuple(children))

    def _and_expr(self) -> Node:
        children = [self._with_expr()]
        while self._peek() is not None and self._peek().kind == "AND":
            self._next()
            children.append(self._with_expr())
        return children[0] if len(children) == 1 else And(tuple(children))

    def _with_expr(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "(":
            self._next()
            node = self._expression()
            self._expect(")")
            return node
        ident = self._expect_id()
        nxt = self._peek()
        if nxt is not None and nxt.kind == "WITH":
            self._next()
            exception = self._expect_id()
            return License(ident, exception)
        return License(ident)

    def _expect_id(self) -> str:
        tok = self._next()
        if tok.kind != "ID":
            raise LicenseExpressionSyntaxError(
                f"expected a license identifier but found {tok.text!r} "
                f"in {self._source!r}"
            )
        return tok.text


def parse_license_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionSyntaxError` (or its subclass
    :class:`UnknownOperatorError`) for anything malformed.
    """
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionSyntaxError("empty license expression")
    return _Parser(tokens, text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX ids.

    Entries are matched case-insensitively.  An entry may be a bare license id
    (``GPL-2.0-only``) or a whole ``ID WITH EXCEPTION`` pair.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            normalised = frozenset(_norm(x) for x in getattr(self, name))
            object.__setattr__(self, name, normalised)

    def decide_key(self, key: str) -> str | None:
        """Decision for a normalised key, or ``None`` if no list names it."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def decide_license(self, lic: License) -> tuple[str, str]:
        """Decide one license leaf.  Returns ``(decision, reason)``."""
        if lic.exception is not None:
            whole = lic.whole()
            decision = self.decide_key(whole)
            if decision is not None:
                return decision, f"{whole} is listed as {decision}"
        base = lic.identifier.upper()
        decision = self.decide_key(base)
        if decision is None:
            return DENY, f"{lic.identifier} is on no policy list"
        return decision, f"{base} is listed as {decision}"


def _norm(text: str) -> str:
    return " ".join(str(text).split()).upper()


@dataclass(frozen=True)
class LeafDecision:
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    decision: str
    leaves: tuple[LeafDecision, ...] = field(default_factory=tuple)


def _combine(node: Node, policy: LicensePolicy, leaves: list[LeafDecision]) -> str:
    if isinstance(node, License):
        decision, reason = policy.decide_license(node)
        leaves.append(LeafDecision(node.whole(), decision, reason))
        return decision
    results = [_combine(child, policy, leaves) for child in node.children]
    if isinstance(node, Or):
        return max(results, key=_RANK.__getitem__)
    return min(results, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and evaluate one expression.  Raises on syntax errors."""
    node = parse_license_expression(text)
    leaves: list[LeafDecision] = []
    decision = _combine(node, policy, leaves)
    return ExpressionDecision(text, decision, tuple(leaves))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reason: str
    leaves: tuple[LeafDecision, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class InventoryReport:
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(c.decision == ALLOW for c in self.components)

    def count(self, decision: str) -> int:
        return sum(1 for c in self.components if c.decision == decision)


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name") or "")
    version = component.get("version")
    version_s = None if version is None else str(version)
    raw = component.get("license")
    if not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(
            name, version_s, None, DENY, "license is missing or not a string"
        )
    try:
        result = evaluate_expression(raw, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version_s, raw, DENY, f"malformed license: {exc}"
        )
    return ComponentDecision(
        name, version_s, raw, result.decision,
        f"expression evaluates to {result.decision}", result.leaves,
    )


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> InventoryReport:
    """Judge every component against ``policy``.

    Components with a missing or malformed license are denied with a reason;
    the rest are still evaluated.  The report passes only if all are allowed.
    """
    decided = tuple(_decide_component(c, policy) for c in components)
    return InventoryReport(decided)

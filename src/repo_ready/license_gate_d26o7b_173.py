"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar
(``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" idstring )?
    primary    := "(" expression ")" | idstring

``WITH`` is only allowed directly after a license id, as in SPDX.  Operators
are upper-case keywords; anything malformed, or an operator-like word such as
``XOR`` or a lower-case ``or``, raises :class:`SpdxSyntaxError` (or its
subclass :class:`UnknownOperatorError`).  The parser never guesses.

Policy evaluation works per license:

- the whole ``LICENSE WITH EXCEPTION`` string is looked up first (ids match
  case-insensitively); if any list names it, that list decides;
- otherwise the license id alone decides;
- deny wins over review, review over allow, and a license on no list is denied.

Operators combine decisions: ``OR`` takes the best (least restrictive) of its
parts, ``AND`` the worst.

A component whose license is missing or malformed is denied with a reason and
the remaining components are still judged.  :func:`evaluate_inventory` returns
one :class:`ComponentDecision` per component; the gate passes only when every
component is ``allow``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxError",
    "SpdxSyntaxError",
    "UnknownOperatorError",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "parse_spdx",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Lower value = less restrictive.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_MAX_DEPTH = 64
_IDSTRING_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*")
_RESERVED_WORDS = {"XOR", "NOT", "NAND", "NOR", "XNOR", "IF", "THEN", "ELSE"}


class SpdxError(ValueError):
    """Base class for SPDX expression errors."""


class SpdxSyntaxError(SpdxError):
    """The SPDX expression is malformed."""


class UnknownOperatorError(SpdxSyntaxError):
    """The expression uses an operator this evaluator does not support."""


@dataclass(frozen=True)
class LicenseRef:
    """A license id, optionally qualified by ``WITH`` an exception id."""

    license_id: str
    exception: Optional[str] = None

    def key(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"

    def __str__(self) -> str:
        return self.key()


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[LicenseRef, AndNode, OrNode]


# ---------------------------------------------------------------- parsing

def _tokenize(text: str) -> list:
    tokens: list = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        else:
            m = _IDSTRING_RE.match(text, i)
            if not m:
                raise SpdxSyntaxError(f"unexpected character {ch!r} at position {i}")
            word = m.group(0)
            i = m.end()
            if word in ("AND", "OR", "WITH"):
                tokens.append(word)
            elif word.upper() in ("AND", "OR", "WITH") or word.upper() in _RESERVED_WORDS:
                raise UnknownOperatorError(
                    f"unknown or misspelt operator {word!r}; operators must be upper-case AND, OR, WITH"
                )
            else:
                tokens.append(("ID", word))
    return tokens


class _Parser:
    def __init__(self, tokens: list, text: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._text = text
        self._depth = 0

    def _peek(self):
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self):
        tok = self._peek()
        if tok is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return tok

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expression()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._describe(self._peek())!r} in {self._text!r}")
        return node

    @staticmethod
    def _describe(tok) -> str:
        return tok[1] if isinstance(tok, tuple) else tok

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = OrNode(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._next()
            node = AndNode(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        primary = self._primary()
        if self._peek() == "WITH":
            if not isinstance(primary, LicenseRef) or primary.exception is not None:
                raise SpdxSyntaxError("WITH must follow a single license id")
            self._next()
            tok = self._next()
            if not (isinstance(tok, tuple)):
                raise SpdxSyntaxError(f"WITH must be followed by an exception id, got {tok!r}")
            return LicenseRef(primary.license_id, tok[1])
        return primary

    def _primary(self) -> Node:
        tok = self._next()
        if tok == "(":
            self._depth += 1
            if self._depth > _MAX_DEPTH:
                raise SpdxSyntaxError("expression nested too deeply")
            node = self._expression()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._next()
            self._depth -= 1
            return node
        if isinstance(tok, tuple):
            return LicenseRef(tok[1])
        raise SpdxSyntaxError(f"expected a license id or '(', got {tok!r} in {self._text!r}")


def parse_spdx(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` (or :class:`UnknownOperatorError`) on any
    malformed input.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"license expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("empty license expression")
    return _Parser(_tokenize(text), text).parse()


# ---------------------------------------------------------------- policy

def _normalise_ids(values: Iterable[str]) -> frozenset:
    out = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"invalid license id in policy: {value!r}")
        out.add(value.strip().upper())
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX ids.

    Ids (and ``ID WITH EXCEPTION`` strings) match case-insensitively.
    """

    allowed: frozenset = field(default_factory=frozenset)
    denied: frozenset = field(default_factory=frozenset)
    review: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise_ids(self.allowed))
        object.__setattr__(self, "denied", _normalise_ids(self.denied))
        object.__setattr__(self, "review", _normalise_ids(self.review))

    def decide_key(self, key: str) -> Optional[tuple]:
        """Return ``(decision, list_name)`` if a list names *key*, else ``None``.

        When several lists name the key, the denylist wins, then review.
        """
        k = key.upper()
        if k in self.denied:
            return DENY, "denied"
        if k in self.review:
            return REVIEW, "review"
        if k in self.allowed:
            return ALLOW, "allowed"
        return None

    def decide_leaf(self, ref: LicenseRef) -> tuple:
        """Decide one license (with optional exception) and give a reason."""
        if ref.exception is not None:
            whole = self.decide_key(ref.key())
            if whole is not None:
                decision, where = whole
                return decision, f"'{ref.key()}' is on the {where} list"
        alone = self.decide_key(ref.license_id)
        if alone is not None:
            decision, where = alone
            return decision, f"'{ref.license_id}' is on the {where} list"
        return DENY, f"'{ref.key()}' is on no policy list"


def _evaluate_node(node: Node, policy: LicensePolicy, trail: list) -> str:
    if isinstance(node, LicenseRef):
        decision, reason = policy.decide_leaf(node)
        trail.append(f"{node.key()}: {decision} ({reason})")
        return decision
    left = _evaluate_node(node.left, policy, trail)
    right = _evaluate_node(node.right, policy, trail)
    if isinstance(node, OrNode):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> tuple:
    """Evaluate an SPDX expression. Returns ``(decision, reasons)``.

    Raises :class:`SpdxSyntaxError` for malformed expressions.
    """
    node = parse_spdx(text)
    trail: list = []
    decision = _evaluate_node(node, policy, trail)
    return decision, tuple(trail)


# ---------------------------------------------------------------- inventory

@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str] = None
    version: Optional[str] = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Optional[str]
    decision: str
    reason: str
    trail: tuple = ()


@dataclass(frozen=True)
class GateReport:
    decisions: tuple

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> tuple:
        return tuple(d for d in self.decisions if d.decision == decision)


def _as_component(item) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(
            name=str(item.get("name", "")),
            license=item.get("license"),
            version=item.get("version"),
        )
    raise TypeError(f"unsupported component record: {type(item).__name__}")


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expr = component.license
    if expr is None or not isinstance(expr, str) or not expr.strip():
        return ComponentDecision(
            component.name, expr, DENY, "license is missing"
        )
    try:
        decision, trail = evaluate_expression(expr, policy)
    except SpdxSyntaxError as exc:
        return ComponentDecision(
            component.name, expr, DENY, f"malformed license expression: {exc}"
        )
    return ComponentDecision(
        component.name, expr, decision, f"expression evaluates to {decision}", trail
    )


def evaluate_inventory(
    components: Sequence[Union[Component, Mapping]], policy: LicensePolicy
) -> GateReport:
    """Judge every component; a bad component is denied without stopping the rest."""
    decisions = tuple(
        _decide_component(_as_component(item), policy) for item in components
    )
    return GateReport(decisions)

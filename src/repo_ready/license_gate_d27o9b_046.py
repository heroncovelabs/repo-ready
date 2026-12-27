"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary [ "WITH" exception-id ]
    primary    := license-id | "(" expression ")"

``AND`` binds tighter than ``OR``; ``WITH`` attaches one exception to one
license.  Operator keywords are case-insensitive.  Anything that does not fit
the grammar (unbalanced parentheses, a dangling operator, an unknown character,
a second ``WITH``, trailing tokens, ...) raises :class:`SPDXExpressionError`.

Policy decisions
----------------
Each license is decided first, on its own:

- ``deny``: on the denylist, or on no list at all (fail closed);
- ``review``: on the review list;
- ``allow``: on the allowlist.

When several lists name the same license the denylist wins, then review.
A ``WITH`` term is looked up as a whole (``"GPL-2.0-only WITH
Classpath-exception-2.0"``) first; if no list names the whole, the bare
license id alone decides.

Combination: ``OR`` takes the best of its operands (allow > review > deny),
``AND`` takes the worst (deny > review > allow).

Lookups are case-insensitive.  A component whose license is missing, empty or
malformed is denied with a reason; the other components are still judged.
:func:`evaluate_inventory` passes only when every component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<ident>[A-Za-z0-9][A-Za-z0-9.+\-:]*)
    """,
    re.VERBOSE,
)

_KEYWORDS = {"AND", "OR", "WITH"}


class SPDXExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def key(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"

    def __str__(self) -> str:
        return self.key()


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and parser
# --------------------------------------------------------------------------


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SPDXExpressionError(
                f"unexpected character {text[pos]!r} at position {pos} in {text!r}"
            )
        kind = match.lastgroup
        assert kind is not None
        if kind != "ws":
            value = match.group(kind)
            if kind == "ident" and value.upper() in _KEYWORDS:
                tokens.append((value.upper(), value))
            else:
                tokens.append((kind, value))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SPDXExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def _fail(self, message: str) -> SPDXExpressionError:
        return SPDXExpressionError(f"{message} in {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._fail("empty expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            raise self._fail(f"unexpected token {token[1]!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok[0] == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while (tok := self._peek()) is not None and tok[0] == "AND":
            self._next()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        primary = self._primary()
        tok = self._peek()
        if tok is not None and tok[0] == "WITH":
            if not isinstance(primary, License) or primary.exception is not None:
                raise self._fail("WITH must follow a single license id")
            self._next()
            exc = self._next()
            if exc[0] != "ident":
                raise self._fail(f"expected exception id after WITH, got {exc[1]!r}")
            return License(primary.license_id, exc[1])
        return primary

    def _primary(self) -> Node:
        kind, value = self._next()
        if kind == "lparen":
            node = self._expression()
            closing = self._peek()
            if closing is None or closing[0] != "rparen":
                raise self._fail("missing closing parenthesis")
            self._next()
            return node
        if kind == "ident":
            return License(value)
        if kind == "rparen":
            raise self._fail("unbalanced closing parenthesis")
        raise self._fail(f"expected license id, got {value!r}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXExpressionError` for anything malformed.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError(f"expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _normalise_key(value: str) -> str:
    return " ".join(value.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license keys.

    Keys are license ids or whole ``WITH`` terms; matching ignores case and
    extra whitespace.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            allowed=frozenset(_normalise_key(v) for v in allowed),
            denied=frozenset(_normalise_key(v) for v in denied),
            review=frozenset(_normalise_key(v) for v in review),
        )

    def decide_key(self, key: str) -> str | None:
        """Decision for one named key, or ``None`` if no list names it."""
        norm = _normalise_key(key)
        if norm in self.denied:
            return DENY
        if norm in self.review:
            return REVIEW
        if norm in self.allowed:
            return ALLOW
        return None

    def decide_license(self, lic: License) -> str:
        """Decide one license term: whole ``WITH`` term first, then the id."""
        if lic.exception is not None:
            whole = self.decide_key(lic.key())
            if whole is not None:
                return whole
        return self.decide_key(lic.license_id) or DENY


def evaluate_node(node: Node, policy: LicensePolicy) -> str:
    """Evaluate a parsed expression against the policy."""
    if isinstance(node, License):
        return policy.decide_license(node)
    left = evaluate_node(node.left, policy)
    right = evaluate_node(node.right, policy)
    if isinstance(node, Or):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    """Parse and evaluate an expression; raises :class:`SPDXExpressionError`."""
    return evaluate_node(parse_expression(text), policy)


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: Any = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _coerce_component(item: Component | Mapping[str, Any]) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(name=str(item.get("name", "")), license=item.get("license"))
    raise TypeError(f"unsupported component record: {type(item).__name__}")


def evaluate_component(component: Component | Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component.  Never raises for bad license data."""
    comp = _coerce_component(component)
    raw = comp.license
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(comp.name, None, DENY, "license missing")
    if not isinstance(raw, str):
        return ComponentDecision(comp.name, None, DENY, "license is not a string")
    try:
        decision = evaluate_expression(raw, policy)
    except SPDXExpressionError as exc:
        return ComponentDecision(comp.name, raw, DENY, f"malformed license: {exc}")
    reason = {
        ALLOW: "allowed by policy",
        REVIEW: "copyleft review required",
        DENY: "denied by policy or not on any list",
    }[decision]
    return ComponentDecision(comp.name, raw, decision, reason)


def evaluate_inventory(
    components: Sequence[Component | Mapping[str, Any]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge every component; the report passes only if all are ``allow``."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse` turns an SPDX license expression such as
  ``(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0`` into
  an AST using a recursive-descent parser.  Grammar::

      expr      := and_expr ( "OR" and_expr )*
      and_expr  := term ( "AND" term )*
      term      := ID [ "WITH" ID ] | "(" expr ")"

  ``AND`` binds tighter than ``OR``; ``WITH`` binds to a simple license id only.
  Operators are matched case-insensitively; license ids are matched
  case-insensitively as well.  Anything malformed raises
  :class:`LicenseExpressionError` (including unknown operators).

- :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Each *leaf* (a license, or a ``LICENSE WITH
  EXCEPTION`` pair) is decided on its own:

  1. if the whole ``LICENSE WITH EXCEPTION`` pair is named on any list, that
     list decides; otherwise the license alone decides (for a plain license
     the two are the same);
  2. on several lists the denylist wins, then review, then allowlist;
  3. a license on no list is denied (fail-closed).

  Decisions are combined over the AST: ``OR`` takes the best of its operands
  (allow < review < deny) and ``AND`` the worst.

- :func:`evaluate_inventory` judges every component of an inventory.  A
  component whose license is missing or malformed is denied with a reason and
  the remaining components are still judged.  The gate passes only when every
  component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "Decision",
    "LicenseExpressionError",
    "LicenseNode",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "parse",
    "LicensePolicy",
    "LeafDecision",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]


class Decision(IntEnum):
    """Ordered so that ``max`` is the worst and ``min`` the best outcome."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.name.lower()


ALLOW = Decision.ALLOW
REVIEW = Decision.REVIEW
DENY = Decision.DENY


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators included."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    @property
    def base_key(self) -> str:
        return self.license_id.lower()

    @property
    def whole_key(self) -> str:
        if self.exception is None:
            return self.license_id.lower()
        return f"{self.license_id} WITH {self.exception}".lower()

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    left: "LicenseNode"
    right: "LicenseNode"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrNode:
    left: "LicenseNode"
    right: "LicenseNode"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


LicenseNode = Union[LicenseRef, AndNode, OrNode]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[^\s()]+)
    """,
    re.VERBOSE,
)

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+\-:]*$")
_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "id", "and", "or", "with", "lparen", "rparen", "end"
    text: str
    pos: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(expression):
        match = _TOKEN_RE.match(expression, pos)
        if match is None:  # pragma: no cover - the regex matches any char
            raise LicenseExpressionError(f"unexpected character at {pos}")
        kind = match.lastgroup
        text = match.group()
        if kind == "word":
            upper = text.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper.lower(), text, pos))
            elif _ID_RE.match(text):
                tokens.append(_Token("id", text, pos))
            else:
                raise LicenseExpressionError(
                    f"invalid license identifier {text!r} at position {pos}"
                )
        elif kind == "lparen":
            tokens.append(_Token("lparen", text, pos))
        elif kind == "rparen":
            tokens.append(_Token("rparen", text, pos))
        pos = match.end()
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    @property
    def _current(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        if token.kind != "end":
            self._index += 1
        return token

    def _error(self, message: str, token: _Token | None = None) -> LicenseExpressionError:
        token = token or self._current
        where = "end of expression" if token.kind == "end" else f"{token.text!r} at position {token.pos}"
        return LicenseExpressionError(f"{message} ({where}) in {self._expression!r}")

    def parse(self) -> LicenseNode:
        if self._current.kind == "end":
            raise self._error("empty license expression")
        node = self._expr()
        if self._current.kind == "rparen":
            raise self._error("unbalanced ')'")
        if self._current.kind != "end":
            raise self._error("unexpected token")
        return node

    def _expr(self) -> LicenseNode:
        node = self._and_expr()
        while self._current.kind == "or":
            self._advance()
            node = OrNode(node, self._and_expr())
        return node

    def _and_expr(self) -> LicenseNode:
        node = self._term()
        while self._current.kind == "and":
            self._advance()
            node = AndNode(node, self._term())
        return node

    def _term(self) -> LicenseNode:
        token = self._current
        if token.kind == "lparen":
            self._advance()
            node = self._expr()
            if self._current.kind != "rparen":
                raise self._error("expected ')'")
            self._advance()
            self._check_after_term()
            return node
        if token.kind == "id":
            self._advance()
            exception = None
            if self._current.kind == "with":
                self._advance()
                exc = self._current
                if exc.kind != "id":
                    raise self._error("expected exception id after WITH")
                self._advance()
                exception = exc.text
            self._check_after_term()
            return LicenseRef(token.text, exception)
        if token.kind == "end":
            raise self._error("expected license id or '('")
        if token.kind == "rparen":
            raise self._error("expected license id or '(' before ')'")
        if token.kind in ("and", "or", "with"):
            raise self._error(f"expected license id before {token.text!r}")
        raise self._error("unexpected token")  # pragma: no cover

    def _check_after_term(self) -> None:
        # Two adjacent operands, e.g. "MIT XOR Apache-2.0" or "MIT Apache-2.0",
        # mean an operator we do not know (or a missing one).
        if self._current.kind == "id":
            raise self._error(f"unknown operator {self._current.text!r}")
        if self._current.kind == "lparen":
            raise self._error("missing operator before '('")


def parse(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input, including
    unknown operators, unbalanced parentheses and empty expressions.
    """

    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, not {type(expression).__name__}"
        )
    if not expression.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(expression).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _normalise(ids: Iterable[str]) -> frozenset[str]:
    out = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"invalid license id in policy list: {item!r}")
        out.add(item.strip().lower())
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Ids (and ``LICENSE WITH EXCEPTION`` pairs) match case-insensitively.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise(self.allowed))
        object.__setattr__(self, "denied", _normalise(self.denied))
        object.__setattr__(self, "review", _normalise(self.review))

    def decide_key(self, key: str) -> tuple[Decision, str] | None:
        """Decide a normalised key named on a list, or ``None`` if on no list."""

        if key in self.denied:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "copyleft review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None

    def decide_leaf(self, leaf: LicenseRef) -> tuple[Decision, str]:
        named = self.decide_key(leaf.whole_key)
        if named is not None:
            return named
        if leaf.exception is not None:
            base = self.decide_key(leaf.base_key)
            if base is not None:
                return base
        return DENY, "not on any policy list"


@dataclass(frozen=True)
class LeafDecision:
    license: str
    decision: Decision
    source: str
    matched_key: str | None = None

    def __str__(self) -> str:
        return f"{self.license}: {self.decision} ({self.source})"


def _evaluate_node(node: LicenseNode, policy: LicensePolicy, leaves: list[LeafDecision]) -> Decision:
    if isinstance(node, LicenseRef):
        decision, source = policy.decide_leaf(node)
        leaves.append(LeafDecision(str(node), decision, source, node.whole_key))
        return decision
    if isinstance(node, OrNode):
        left = _evaluate_node(node.left, policy, leaves)
        right = _evaluate_node(node.right, policy, leaves)
        return min(left, right)
    if isinstance(node, AndNode):
        left = _evaluate_node(node.left, policy, leaves)
        right = _evaluate_node(node.right, policy, leaves)
        return max(left, right)
    raise TypeError(f"unknown AST node {node!r}")  # pragma: no cover


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[Decision, tuple[LeafDecision, ...]]:
    """Return the combined decision and the per-license decisions.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """

    leaves: list[LeafDecision] = []
    decision = _evaluate_node(parse(expression), policy, leaves)
    return decision, tuple(leaves)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: Decision
    reasons: tuple[str, ...]
    leaves: tuple[LeafDecision, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return self.decision is ALLOW


def evaluate_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Judge one component record with ``name``, ``version`` and ``license`` keys.

    Never raises for a bad license: a missing or malformed license is denied
    with a reason.
    """

    name = component.get("name")
    name = str(name) if name is not None else ""
    version = component.get("version")
    version = str(version) if version is not None else None
    expression = component.get("license")

    if expression is None or (isinstance(expression, str) and not expression.strip()):
        return ComponentDecision(
            name, version, None, DENY, ("missing license: denied",)
        )
    if not isinstance(expression, str):
        return ComponentDecision(
            name, version, repr(expression), DENY,
            (f"malformed license: expected a string, got {type(expression).__name__}",),
        )
    try:
        decision, leaves = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed license: {exc}",)
        )
    reasons = tuple(str(leaf) for leaf in leaves)
    return ComponentDecision(name, version, expression, decision, reasons, leaves)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    @property
    def violations(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)

    def counts(self) -> dict[str, int]:
        out = {str(d): 0 for d in Decision}
        for d in self.decisions:
            out[str(d.decision)] += 1
        return out


def evaluate_inventory(components: Iterable[Mapping[str, Any]], policy: LicensePolicy) -> GateReport:
    """Judge every component; the gate passes only if all are ``allow``."""

    return GateReport(tuple(evaluate_component(c, policy) for c in components))

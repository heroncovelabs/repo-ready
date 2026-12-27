"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  The module has three layers:

1. :func:`parse_expression` -- a recursive-descent parser for SPDX license
   expressions with ``AND``, ``OR``, ``WITH`` and parentheses.  ``AND`` binds
   tighter than ``OR``; ``WITH`` binds to a single license id and an optional
   trailing ``+`` ("or later") is part of the id.  Malformed input raises
   :class:`SpdxSyntaxError`; a bare word in operator position that is not
   ``AND``/``OR``/``WITH`` raises :class:`UnknownOperatorError`.  Both derive
   from :class:`SpdxExpressionError`.

2. :func:`evaluate_expression` -- judges an expression against a
   :class:`LicensePolicy`.  Every license leaf is decided first:

   - the whole leaf (``"ID WITH EXCEPTION"``) is looked up first; if no list
     names the whole, the license id alone decides;
   - on several lists the denylist wins, then the review list, then the
     allowlist;
   - a license on no list at all is denied (fail-closed).

   The leaves are then combined with three-valued logic on the ordering
   ``allow < review < deny``: ``OR`` takes the best (minimum) of its operands
   and ``AND`` the worst (maximum).

3. :func:`evaluate_inventory` -- judges a list of components (``name`` and
   ``license`` each) and returns a :class:`GateReport` with one
   :class:`ComponentDecision` per component.  A component whose license is
   missing, not a string, or malformed is denied with a reason and the other
   components are still judged; the parser never escapes this layer.

The gate passes only when every component is ``allow``; ``review`` and
``deny`` both fail it.  Identifiers match case-insensitively.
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
    "DECISIONS",
    "SpdxExpressionError",
    "SpdxSyntaxError",
    "UnknownOperatorError",
    "LicenseTerm",
    "CompoundExpression",
    "Expression",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "ComponentDecision",
    "GateReport",
    "MAX_NESTING_DEPTH",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

#: Maximum parenthesis nesting accepted by the parser (fail-closed guard
#: against stack exhaustion on hostile input).
MAX_NESTING_DEPTH = 64


class SpdxExpressionError(ValueError):
    """Base class for every error raised while parsing an SPDX expression."""


class SpdxSyntaxError(SpdxExpressionError):
    """The expression is malformed (empty, unbalanced, dangling operator...)."""


class UnknownOperatorError(SpdxExpressionError):
    """A bare word appears where an operator is expected and is not a known one."""


_OPERATORS = frozenset({"AND", "OR", "WITH"})

# An identifier is a run of id characters, optionally followed by "+" directly
# attached (the SPDX "or later" suffix).  Whitespace separates tokens.
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.\-:]+\+?))")


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally with a ``WITH`` exception."""

    spdx_id: str
    exception: str | None = None

    def to_text(self) -> str:
        text = self.spdx_id
        if self.exception is not None:
            text = f"{text} WITH {self.exception}"
        return text


@dataclass(frozen=True)
class CompoundExpression:
    """``left OP right`` where ``OP`` is ``AND`` or ``OR``."""

    operator: str
    left: Expression
    right: Expression

    def to_text(self) -> str:
        return f"({self.left.to_text()} {self.operator} {self.right.to_text()})"


Expression = Union[LicenseTerm, CompoundExpression]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    length = len(text)
    while pos < length:
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        if match.group(1):
            tokens.append(("LPAREN", "("))
        elif match.group(2):
            tokens.append(("RPAREN", ")"))
        else:
            word = match.group(3)
            if word in _OPERATORS:
                tokens.append(("OP", word))
            elif word.upper() in _OPERATORS:
                # Operators are case-sensitive in SPDX; reject "and"/"or"/"with".
                tokens.append(("BAD", word))
            else:
                tokens.append(("ID", word))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        expression  := and_expr ( "OR" and_expr )*
        and_expr    := with_expr ( "AND" with_expr )*
        with_expr   := primary ( "WITH" ID )?
        primary     := ID | "(" expression ")"
    """

    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self._tokens = list(tokens)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> Expression:
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            kind, value = leftover
            if kind == "RPAREN":
                raise SpdxSyntaxError("unbalanced ')'")
            if kind == "BAD" or (kind == "ID" and value.isalpha()):
                raise UnknownOperatorError(f"unknown operator {value!r}")
            raise SpdxSyntaxError(f"unexpected token {value!r}")
        return node

    def _expression(self) -> Expression:
        node = self._and_expr()
        while (token := self._peek()) is not None and token == ("OP", "OR"):
            self._advance()
            node = CompoundExpression("OR", node, self._and_expr())
        return node

    def _and_expr(self) -> Expression:
        node = self._with_expr()
        while (token := self._peek()) is not None and token == ("OP", "AND"):
            self._advance()
            node = CompoundExpression("AND", node, self._with_expr())
        return node

    def _with_expr(self) -> Expression:
        node = self._primary()
        token = self._peek()
        if token is not None and token == ("OP", "WITH"):
            if not isinstance(node, LicenseTerm) or node.exception is not None:
                raise SpdxSyntaxError("WITH must follow a single license id")
            self._advance()
            exc = self._peek()
            if exc is None or exc[0] != "ID":
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            self._advance()
            node = LicenseTerm(node.spdx_id, exc[1])
        return node

    def _primary(self) -> Expression:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        kind, value = token
        if kind == "ID":
            self._advance()
            return LicenseTerm(value)
        if kind == "LPAREN":
            self._advance()
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise SpdxSyntaxError(
                    f"expression nested deeper than {MAX_NESTING_DEPTH} levels"
                )
            node = self._expression()
            closing = self._peek()
            if closing is None or closing[0] != "RPAREN":
                raise SpdxSyntaxError("missing ')'")
            self._advance()
            self._depth -= 1
            return node
        if kind == "BAD" or (kind == "ID" and value.isalpha()):
            raise UnknownOperatorError(f"unknown operator {value!r}")
        if kind == "OP":
            raise SpdxSyntaxError(f"operator {value!r} without left operand")
        raise SpdxSyntaxError(f"unexpected token {value!r}")


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression into a tree.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operator words.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("empty license expression")
    return _Parser(tokens).parse()


def _norm(value: str) -> str:
    """Normalise an id or ``ID WITH EXC`` key for case-insensitive matching."""
    return " ".join(value.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries may be plain ids (``"MIT"``) or whole expressions with an
    exception (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Matching is
    case-insensitive.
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
    ) -> LicensePolicy:
        return cls(
            allowed=frozenset(_norm(s) for s in allowed),
            denied=frozenset(_norm(s) for s in denied),
            review=frozenset(_norm(s) for s in review),
        )

    def decide_key(self, key: str) -> str | None:
        """Return the decision named for ``key`` or None if no list names it.

        When several lists name the key the denylist wins, then review, then
        allowlist.
        """
        normalized = _norm(key)
        if normalized in self.denied:
            return DENY
        if normalized in self.review:
            return REVIEW
        if normalized in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class LeafDecision:
    """The decision for one ``license [WITH exception]`` leaf."""

    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    """Outcome of evaluating a whole expression against a policy."""

    expression: str
    decision: str
    leaves: tuple[LeafDecision, ...] = ()


def _decide_leaf(term: LicenseTerm, policy: LicensePolicy) -> LeafDecision:
    text = term.to_text()
    if term.exception is not None:
        whole = policy.decide_key(text)
        if whole is not None:
            return LeafDecision(text, whole, f"{text}: named as a whole by the policy")
    alone = policy.decide_key(term.spdx_id)
    if alone is None:
        return LeafDecision(
            text, DENY, f"{term.spdx_id}: not on any policy list (unknown license)"
        )
    if term.exception is not None:
        return LeafDecision(
            text, alone, f"{term.spdx_id}: decided by the license alone ({alone})"
        )
    return LeafDecision(text, alone, f"{term.spdx_id}: {alone}")


def _collect(node: Expression, policy: LicensePolicy, out: list[LeafDecision]) -> str:
    if isinstance(node, LicenseTerm):
        leaf = _decide_leaf(node, policy)
        out.append(leaf)
        return leaf.decision
    left = _collect(node.left, policy, out)
    right = _collect(node.right, policy, out)
    if node.operator == "OR":
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and judge ``text`` against ``policy``.

    Syntax errors propagate as :class:`SpdxExpressionError` subclasses.
    """
    tree = parse_expression(text)
    leaves: list[LeafDecision] = []
    decision = _collect(tree, policy, leaves)
    return ExpressionDecision(
        expression=text.strip(), decision=decision, leaves=tuple(leaves)
    )


@dataclass(frozen=True)
class ComponentDecision:
    """Per-component verdict with a human-readable reason."""

    name: str
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Result of gating a whole inventory."""

    components: tuple[ComponentDecision, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.decision == ALLOW for c in self.components)

    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision != ALLOW)


def _judge_component(name: str, license_value: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(license_value, str) or not license_value.strip():
        return ComponentDecision(
            name, license_value, DENY, "missing or non-string license declaration"
        )
    try:
        result = evaluate_expression(license_value, policy)
    except SpdxExpressionError as exc:
        return ComponentDecision(
            name, license_value, DENY, f"malformed license expression: {exc}"
        )
    reason = "; ".join(leaf.reason for leaf in result.leaves)
    return ComponentDecision(name, license_value, result.decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge each component's ``license`` field against ``policy``.

    Each component is a mapping with ``name`` and ``license`` keys.  Components
    are reported in input order.  Every component is judged even when earlier
    ones are malformed.
    """
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name = component.get("name") if isinstance(component, Mapping) else None
        if not isinstance(name, str) or not name:
            name = f"<component {index}>"
        license_value = component.get("license") if isinstance(component, Mapping) else None
        decisions.append(_judge_component(name, license_value, policy))
    counts = {d: 0 for d in DECISIONS}
    for decision in decisions:
        counts[decision.decision] += 1
    return GateReport(components=tuple(decisions), counts=counts)

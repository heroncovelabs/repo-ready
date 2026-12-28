"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser supporting ``AND``,
``OR``, ``WITH <exception>`` and parentheses. Malformed input raises
:class:`LicenseExpressionError` (or its subclass :class:`UnknownOperatorError`);
the gate never guesses at what an invalid expression meant.

Policy semantics:

* Each simple license (or a ``LICENSE WITH EXCEPTION`` pair) gets one verdict:
  ``deny`` if it is on the denylist or on no list, ``review`` if it is on the
  review list, ``allow`` if it is on the allowlist. The denylist wins when
  several lists name the same id.
* A ``LICENSE WITH EXCEPTION`` pair is looked up as a whole first. If any list
  names the whole pair, that decides (denylist precedence still applies). If no
  list names the whole pair, the license id alone decides.
* ``OR`` takes the best verdict of its operands (allow < review < deny);
  ``AND`` takes the worst.
* Ids are compared case-insensitively.
* A component whose license is missing or malformed is denied with a reason;
  the remaining components are still judged.

Only the Python standard library is used.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "AndExpr",
    "Component",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseRef",
    "OrExpr",
    "UnknownOperatorError",
    "evaluate",
    "evaluate_expression",
    "evaluate_inventory",
    "evaluate_component",
    "leaf_verdicts",
    "parse_expression",
]


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when an expression contains an operator the grammar does not know."""


class Decision(enum.Enum):
    """Verdict for a license or a whole expression."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK: dict[Decision, int] = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A simple license id, optionally qualified by ``WITH exception``."""

    license_id: str
    exception: str | None = None

    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpr:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class OrExpr:
    operands: tuple["Node", ...]


Node = Union[LicenseRef, AndExpr, OrExpr]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

# A word is a license id, optionally ending with "+" (SPDX "or later" form).
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:\-]*\+?")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "OP", "LP", "RP"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    length = len(text)
    while pos < length:
        char = text[pos]
        if char.isspace():
            pos += 1
            continue
        if char == "(":
            tokens.append(_Token("LP", char, pos))
            pos += 1
            continue
        if char == ")":
            tokens.append(_Token("RP", char, pos))
            pos += 1
            continue
        match = _WORD_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {char!r} at position {pos}"
            )
        word = match.group(0)
        if word.upper() in _OPERATORS:
            tokens.append(_Token("OP", word.upper(), pos))
        else:
            tokens.append(_Token("ID", word, pos))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    # -- token helpers -----------------------------------------------------
    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _is_op(self, token: _Token | None, op: str) -> bool:
        return token is not None and token.kind == "OP" and token.value == op

    # -- grammar -----------------------------------------------------------
    # or_expr   := and_expr ( "OR" and_expr )*
    # and_expr  := with_expr ( "AND" with_expr )*
    # with_expr := primary ( "WITH" ID )?
    # primary   := ID | "(" or_expr ")"

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        token = self._peek()
        if token is None:
            return node
        if token.kind == "RP":
            raise LicenseExpressionError(
                f"unbalanced ')' at position {token.pos}"
            )
        if token.kind == "ID":
            raise UnknownOperatorError(
                f"unknown operator {token.value!r} at position {token.pos}"
            )
        raise LicenseExpressionError(
            f"unexpected {token.value!r} at position {token.pos}"
        )

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._is_op(self._peek(), "OR"):
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._is_op(self._peek(), "AND"):
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._is_op(self._peek(), "WITH"):
            with_token = self._advance()
            if not isinstance(node, LicenseRef) or node.exception is not None:
                raise LicenseExpressionError(
                    f"WITH must follow a simple license id (position {with_token.pos})"
                )
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise LicenseExpressionError(
                    f"WITH requires an exception id (position {with_token.pos})"
                )
            self._advance()
            return LicenseRef(node.license_id, exc.value)
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of license expression")
        if token.kind == "ID":
            self._advance()
            return LicenseRef(token.value)
        if token.kind == "LP":
            self._advance()
            node = self._or_expr()
            closing = self._peek()
            if closing is None:
                raise LicenseExpressionError(
                    f"unclosed '(' at position {token.pos}"
                )
            if closing.kind == "ID":
                raise UnknownOperatorError(
                    f"unknown operator {closing.value!r} at position {closing.pos}"
                )
            if closing.kind != "RP":
                raise LicenseExpressionError(
                    f"expected ')' at position {closing.pos}, got {closing.value!r}"
                )
            self._advance()
            return node
        raise LicenseExpressionError(
            f"expected license id or '(' at position {token.pos}, got {token.value!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operator words.
    """

    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license ids.

    Entries may be simple ids (``"MIT"``) or whole ``"ID WITH EXCEPTION"`` pairs.
    Matching is case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = frozenset(_norm(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)


def _verdict_from_lists(
    key: str, policy: LicensePolicy
) -> tuple[Decision, str] | None:
    """Return the verdict for ``key`` if any list names it (denylist wins)."""

    if key in policy.denied:
        return Decision.DENY, "on denylist"
    if key in policy.review:
        return Decision.REVIEW, "on copyleft review list"
    if key in policy.allowed:
        return Decision.ALLOW, "on allowlist"
    return None


def _leaf_verdict(ref: LicenseRef, policy: LicensePolicy) -> tuple[Decision, str]:
    if ref.exception is not None:
        whole = _verdict_from_lists(_norm(ref.text()), policy)
        if whole is not None:
            decision, reason = whole
            return decision, f"{reason} (whole expression)"
    alone = _verdict_from_lists(_norm(ref.license_id), policy)
    if alone is None:
        return Decision.DENY, "not on any policy list"
    return alone


def leaf_verdicts(node: Node, policy: LicensePolicy) -> list[tuple[str, Decision, str]]:
    """Return ``(license text, decision, reason)`` for every leaf in ``node``."""

    if isinstance(node, LicenseRef):
        decision, reason = _leaf_verdict(node, policy)
        return [(node.text(), decision, reason)]
    out: list[tuple[str, Decision, str]] = []
    for operand in node.operands:
        out.extend(leaf_verdicts(operand, policy))
    return out


def evaluate(node: Node, policy: LicensePolicy) -> Decision:
    """Combine leaf verdicts: OR takes the best, AND takes the worst."""

    if isinstance(node, LicenseRef):
        return _leaf_verdict(node, policy)[0]
    decisions = [evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpr):
        return min(decisions, key=lambda d: d.rank)
    return max(decisions, key=lambda d: d.rank)


def evaluate_expression(text: str, policy: LicensePolicy) -> Decision:
    """Parse and evaluate ``text``; raises :class:`LicenseExpressionError`."""

    return evaluate(parse_expression(text), policy)


# ---------------------------------------------------------------------------
# Dependency inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "Component":
        name = data.get("name")
        license_value = data.get("license")
        return cls(
            name=str(name) if name is not None else "<unnamed>",
            license=license_value if isinstance(license_value, str) else None,
        )


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: Decision
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""

        return all(d.decision is Decision.ALLOW for d in self.decisions)

    def _with(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.REVIEW)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component. Missing or malformed licenses are denied, never raised."""

    name = component.name
    expression = component.license
    if expression is None or not expression.strip():
        return ComponentDecision(
            name, expression, Decision.DENY, "missing license expression"
        )
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, expression, Decision.DENY, f"malformed license expression: {exc}"
        )
    decision = evaluate(node, policy)
    details = "; ".join(
        f"{text}={verdict.value} ({reason})"
        for text, verdict, reason in leaf_verdicts(node, policy)
    )
    return ComponentDecision(name, expression, decision, details)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge every component in the inventory and return a report."""

    decisions: list[ComponentDecision] = []
    for item in components:
        if isinstance(item, Component):
            component = item
        elif isinstance(item, Mapping):
            component = Component.from_mapping(item)
        else:
            component = Component(name="<invalid entry>", license=None)
        decisions.append(evaluate_component(component, policy))
    return GateReport(tuple(decisions))

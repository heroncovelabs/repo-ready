"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser following the SPDX
grammar::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

``WITH`` binds only to a simple license id. Malformed input and unknown
operators raise :class:`SPDXSyntaxError` (fail-closed).

Policy decisions are made per license id first (denylist wins, a license on
no list is denied). ``OR`` takes the best decision of its operands and ``AND``
the worst. A ``WITH`` term is looked up as a whole before its license id alone.
Ids are matched case-insensitively.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "SPDXError",
    "SPDXSyntaxError",
    "Decision",
    "LicenseNode",
    "CompoundNode",
    "Node",
    "Verdict",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "PolicyReport",
    "parse",
    "evaluate",
    "evaluate_inventory",
]

MAX_DEPTH = 64

_OPERATORS = ("AND", "OR", "WITH")
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9.\-+:_]+$")


class SPDXError(ValueError):
    """Base class for SPDX expression errors."""


class SPDXSyntaxError(SPDXError):
    """Raised for malformed expressions and unknown or misused operators."""


class Decision(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _RANKS[self]


_RANKS = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally qualified with a ``WITH`` exception."""

    license_id: str
    exception: Optional[str] = None

    def whole_key(self) -> Optional[str]:
        if self.exception is None:
            return None
        return _norm(f"{self.license_id} WITH {self.exception}")

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class CompoundNode:
    """An ``AND`` or ``OR`` of two or more operands."""

    operator: str
    children: Tuple["Node", ...]

    def __str__(self) -> str:
        sep = f" {self.operator} "
        return "(" + sep.join(str(c) for c in self.children) + ")"


Node = Union[LicenseNode, CompoundNode]


def _norm(text: str) -> str:
    return " ".join(text.split()).upper()


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "OP", "LPAREN", "RPAREN"
    value: str
    pos: int


def _tokenize(text: str) -> list:
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            word = text[i:j]
            if word in _OPERATORS:
                tokens.append(_Token("OP", word, i))
            elif word.upper() in _OPERATORS:
                raise SPDXSyntaxError(
                    f"operator {word!r} at position {i} must be uppercase"
                )
            elif _LICENSE_ID_RE.match(word):
                tokens.append(_Token("ID", word, i))
            else:
                raise SPDXSyntaxError(
                    f"invalid character or unknown operator {word!r} at position {i}"
                )
            i = j
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> Optional[_Token]:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _describe(self, tok: Optional[_Token]) -> str:
        if tok is None:
            return "end of expression"
        return f"{tok.value!r} at position {tok.pos}"

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._or_expr()
        tok = self._peek()
        if tok is not None:
            raise SPDXSyntaxError(f"unexpected {self._describe(tok)}")
        return node

    def _enter(self) -> None:
        self._depth += 1
        if self._depth > MAX_DEPTH:
            raise SPDXSyntaxError(f"expression nested deeper than {MAX_DEPTH} levels")

    def _leave(self) -> None:
        self._depth -= 1

    def _or_expr(self) -> Node:
        return self._compound("OR", self._and_expr)

    def _and_expr(self) -> Node:
        return self._compound("AND", self._with_expr)

    def _compound(self, operator: str, operand) -> Node:
        self._enter()
        children = [operand()]
        while True:
            tok = self._peek()
            if tok is not None and tok.kind == "OP" and tok.value == operator:
                self._advance()
                children.append(operand())
            else:
                break
        self._leave()
        if len(children) == 1:
            return children[0]
        return CompoundNode(operator, tuple(children))

    def _with_expr(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "LPAREN":
            return self._primary()
        license_node = self._primary()
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise SPDXSyntaxError(
                    f"expected exception id after WITH, got {self._describe(exc)}"
                )
            self._advance()
            return LicenseNode(license_node.license_id, exc.value)
        return license_node

    def _primary(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise SPDXSyntaxError("expected license id or '(', got end of expression")
        if tok.kind == "ID":
            self._advance()
            return LicenseNode(tok.value)
        if tok.kind == "LPAREN":
            self._advance()
            self._enter()
            inner = self._or_expr()
            self._leave()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise SPDXSyntaxError(
                    f"expected ')' to close '(' at position {tok.pos}, got {self._describe(closing)}"
                )
            self._advance()
            return inner
        raise SPDXSyntaxError(f"expected license id or '(', got {self._describe(tok)}")


def parse(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input or unknown operators.
    """
    if not isinstance(expression, str):
        raise SPDXSyntaxError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


# --------------------------------------------------------------------------
# Policy evaluation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str


def _normalize_entries(entries: Iterable[str], label: str) -> frozenset:
    out = set()
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{label} list contains an empty or non-string entry")
        out.add(_norm(entry))
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Entries are license ids, or whole ``"ID WITH EXCEPTION"`` terms. Matching
    is case-insensitive. A license on several lists is denied first, then
    reviewed.
    """

    allowed: frozenset
    denied: frozenset
    review: frozenset

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", _normalize_entries(allowed, "allowed"))
        object.__setattr__(self, "denied", _normalize_entries(denied, "denied"))
        object.__setattr__(self, "review", _normalize_entries(review, "review"))

    def _lookup(self, key: str) -> Optional[Verdict]:
        if key in self.denied:
            return Verdict(Decision.DENY, f"{key} is on the denylist")
        if key in self.review:
            return Verdict(Decision.REVIEW, f"{key} is on the copyleft review list")
        if key in self.allowed:
            return Verdict(Decision.ALLOW, f"{key} is on the allowlist")
        return None

    def judge_leaf(self, node: LicenseNode) -> Verdict:
        """Decide one license term.

        A ``WITH`` term is checked as a whole first. If no list names the
        whole term, the license id alone decides. An id on no list is denied.
        """
        if node.exception is not None:
            whole = self._lookup(node.whole_key())
            if whole is not None:
                return whole
        alone_key = _norm(node.license_id)
        alone = self._lookup(alone_key)
        if alone is not None:
            return alone
        return Verdict(
            Decision.DENY,
            f"{alone_key} is on no policy list (fail-closed)",
        )


def evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    """Evaluate a parsed expression. ``OR`` takes the best, ``AND`` the worst."""
    if isinstance(node, LicenseNode):
        return policy.judge_leaf(node)
    verdicts = [evaluate(child, policy) for child in node.children]
    if node.operator == "OR":
        return min(verdicts, key=lambda v: v.decision.rank)
    if node.operator == "AND":
        return max(verdicts, key=lambda v: v.decision.rank)
    raise SPDXSyntaxError(f"unknown operator {node.operator!r}")


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str]


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Optional[str]
    decision: Decision
    reason: str


@dataclass(frozen=True)
class PolicyReport:
    decisions: Tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(d.decision is Decision.ALLOW for d in self.decisions)

    @property
    def denied(self) -> Tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.DENY)

    @property
    def needs_review(self) -> Tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.REVIEW)


def _judge_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    raw = component.license
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(
            component.name, raw, Decision.DENY, "license is missing (fail-closed)"
        )
    try:
        node = parse(raw)
    except SPDXError as exc:
        return ComponentDecision(
            component.name, raw, Decision.DENY, f"malformed license expression: {exc}"
        )
    verdict = evaluate(node, policy)
    return ComponentDecision(component.name, raw, verdict.decision, verdict.reason)


def evaluate_inventory(
    components: Sequence[Component], policy: LicensePolicy
) -> PolicyReport:
    """Judge every component. A malformed component is denied and the rest are still judged."""
    return PolicyReport(
        tuple(_judge_component(c, policy) for c in components)
    )

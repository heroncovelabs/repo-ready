"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression into an AST using a
recursive-descent parser.  Grammar (``AND`` binds tighter than ``OR``,
parentheses group, ``WITH`` attaches an exception to a single license id)::

    expression := term ( "OR" term )*
    term       := factor ( "AND" factor )*
    factor     := "(" expression ")" | simple
    simple     := LICENSE-ID [ "WITH" EXCEPTION-ID ]

Malformed input raises :class:`SPDXSyntaxError`; an identifier found where an
operator belongs (for example ``MIT XOR Apache-2.0``) raises
:class:`UnknownOperatorError`, a subclass of it.  Both fail closed.

Policy decisions are per license, in this order:

1. ``WITH`` terms: the whole ``"<id> WITH <exception>"`` is looked up first.
   If no list names it, the license id alone decides.
2. A license on the denied list is ``deny``, even if it is also on another
   list.  A license on the review list is ``review``.  A license on the allowed
   list is ``allow``.  A license on no list is ``deny``.

Expressions combine with the SPDX meaning: ``OR`` takes the best of its parts
and ``AND`` the worst, on the order ``allow > review > deny``.  Identifiers
match case-insensitively.

:func:`evaluate_inventory` judges every component of an inventory.  A missing,
non-string or malformed license denies that component with a reason, and the
other components are still judged.  The gate passes only when every component
is ``allow``; ``review`` and ``deny`` both fail it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "LicenseNode",
    "WithNode",
    "AndNode",
    "OrNode",
    "Policy",
    "Verdict",
    "Component",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Ranking used to combine decisions: lower is better.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_MAX_DEPTH = 64

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*")
_OPERATORS = {"AND", "OR", "WITH"}


class SPDXSyntaxError(ValueError):
    """Raised for a malformed SPDX license expression."""


class UnknownOperatorError(SPDXSyntaxError):
    """Raised when an identifier appears where an operator is expected."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseNode:
    license_id: str

    def text(self) -> str:
        return self.license_id


@dataclass(frozen=True)
class WithNode:
    license_id: str
    exception_id: str

    def text(self) -> str:
        return f"{self.license_id} WITH {self.exception_id}"


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"

    def text(self) -> str:
        return f"({self.left.text()} AND {self.right.text()})"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"

    def text(self) -> str:
        return f"({self.left.text()} OR {self.right.text()})"


Node = Union[LicenseNode, WithNode, AndNode, OrNode]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
    value: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(expression)
    while i < n:
        ch = expression[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("(", ch))
            i += 1
        elif ch == ")":
            tokens.append(_Token(")", ch))
            i += 1
        else:
            m = _ID_RE.match(expression, i)
            if not m:
                raise SPDXSyntaxError(
                    f"invalid character {ch!r} at position {i} in {expression!r}"
                )
            word = m.group(0)
            upper = word.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper, word))
            else:
                tokens.append(_Token("ID", word))
            i = m.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._source = expression
        self._tokens = _tokenize(expression)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._expression(0)
        self._expect_end()
        return node

    # -- helpers -----------------------------------------------------------

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _fail(self, message: str) -> SPDXSyntaxError:
        return SPDXSyntaxError(f"{message} in {self._source!r}")

    def _unexpected(self, tok: _Token | None, expected: str) -> SPDXSyntaxError:
        if tok is None:
            return self._fail(f"unexpected end of expression, expected {expected}")
        if tok.kind == "ID":
            return UnknownOperatorError(
                f"unknown operator {tok.value!r} in {self._source!r}, "
                f"expected {expected}"
            )
        return self._fail(f"unexpected token {tok.value!r}, expected {expected}")

    def _expect_end(self) -> None:
        tok = self._peek()
        if tok is not None:
            raise self._unexpected(tok, "end of expression")

    # -- grammar -----------------------------------------------------------

    def _expression(self, depth: int) -> Node:
        if depth > _MAX_DEPTH:
            raise self._fail("expression nested too deeply")
        node = self._term(depth)
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = OrNode(node, self._term(depth))
        return node

    def _term(self, depth: int) -> Node:
        node = self._factor(depth)
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = AndNode(node, self._factor(depth))
        return node

    def _factor(self, depth: int) -> Node:
        tok = self._peek()
        if tok is None:
            raise self._unexpected(tok, "a license or '('")
        if tok.kind == "(":
            self._advance()
            node = self._expression(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise self._unexpected(closing, "')'")
            self._advance()
            return node
        if tok.kind != "ID":
            raise self._unexpected(tok, "a license or '('")
        self._advance()
        nxt = self._peek()
        if nxt is not None and nxt.kind == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise self._unexpected(exc, "an exception id after WITH")
            self._advance()
            return WithNode(tok.value, exc.value)
        return LicenseNode(tok.value)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for an unrecognised operator.
    """
    if not isinstance(expression, str):
        raise SPDXSyntaxError(
            f"license expression must be a string, not {type(expression).__name__}"
        )
    return _Parser(expression).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).lower()


@dataclass(frozen=True)
class Policy:
    """License lists.  Entries match case-insensitively.

    Entries may be a plain license id (``"MIT"``) or a whole ``WITH`` term
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = frozenset(_norm(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)

    def decide(self, key: str) -> str | None:
        """Return the decision for one normalized key, or ``None`` if unlisted."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: tuple[str, ...] = ()


def _evaluate_node(node: Node, policy: Policy) -> tuple[str, list[str]]:
    if isinstance(node, LicenseNode):
        decision = policy.decide(_norm(node.license_id))
        if decision is None:
            return DENY, [f"{node.license_id}: not on any policy list"]
        return decision, [f"{node.license_id}: {decision}"]
    if isinstance(node, WithNode):
        whole = policy.decide(_norm(node.text()))
        if whole is not None:
            return whole, [f"{node.text()}: {whole}"]
        decision = policy.decide(_norm(node.license_id))
        if decision is None:
            return DENY, [f"{node.license_id}: not on any policy list"]
        return decision, [f"{node.license_id} (exception {node.exception_id}): {decision}"]
    left_dec, left_reasons = _evaluate_node(node.left, policy)
    right_dec, right_reasons = _evaluate_node(node.right, policy)
    reasons = left_reasons + right_reasons
    if isinstance(node, OrNode):
        best = min(left_dec, right_dec, key=_RANK.__getitem__)
        return best, reasons
    worst = max(left_dec, right_dec, key=_RANK.__getitem__)
    return worst, reasons


def evaluate_expression(expression: str, policy: Policy) -> Verdict:
    """Evaluate an SPDX expression against a policy.

    Raises :class:`SPDXSyntaxError` (or :class:`UnknownOperatorError`) when the
    expression cannot be parsed.
    """
    node = parse_expression(expression)
    decision, reasons = _evaluate_node(node, policy)
    return Verdict(decision, tuple(reasons))


@dataclass(frozen=True)
class Component:
    name: str
    license: Any = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    passed: bool
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_component(component: Component | Mapping[str, Any], policy: Policy) -> ComponentDecision:
    """Judge one component.  Never raises: problems become ``deny`` decisions."""
    if isinstance(component, Mapping):
        name = str(component.get("name", ""))
        lic = component.get("license")
    else:
        name = str(component.name)
        lic = component.license

    if not isinstance(lic, str) or not lic.strip():
        return ComponentDecision(name, lic, DENY, "missing license")
    try:
        verdict = evaluate_expression(lic, policy)
    except SPDXSyntaxError as exc:
        return ComponentDecision(name, lic, DENY, f"malformed license expression: {exc}")
    return ComponentDecision(name, lic, verdict.decision, "; ".join(verdict.reasons))


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, Any]], policy: Policy
) -> GateReport:
    """Judge every component; the gate passes only if all are ``allow``."""
    decisions = tuple(evaluate_component(c, policy) for c in components)
    passed = all(d.decision == ALLOW for d in decisions)
    return GateReport(passed=passed, decisions=decisions)

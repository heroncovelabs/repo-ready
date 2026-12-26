"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions use the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

``AND`` binds tighter than ``OR``; parentheses group.  ``WITH`` attaches to a
single license id only.  Operators are upper-case words, as in SPDX.  Anything
else that cannot be parsed raises :class:`SPDXExpressionError`
(:class:`UnknownOperatorError` for words used as operators that are not
``AND``, ``OR`` or ``WITH``).

Every license is first decided on its own (see :class:`LicensePolicy`):

- ``deny``   if it is on the denylist, or on no list at all;
- ``review`` if it is on the review (copyleft) list;
- ``allow``  if it is on the allowlist.

When several lists name it, the denylist wins, then the review list.  A
``WITH`` term is looked up as a whole first (``"<id> WITH <exception>"``); if
no list names the whole, the license id alone decides.

Expressions are then combined by severity: ``OR`` takes the most lenient
option (allow < review < deny), ``AND`` the strictest one.

Identifiers match case-insensitively.  A component whose license is missing or
malformed is denied with a reason, and the remaining components are still
judged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Severity ranking: higher is stricter.
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(
    r"""
    \s*
    (?:
        (?P<lparen>\()
      | (?P<rparen>\))
      | (?P<word>[A-Za-z0-9.\-+:]+)
    )
    """,
    re.VERBOSE,
)

_OPERATORS = ("AND", "OR", "WITH")


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class UnknownOperatorError(SPDXExpressionError):
    """Raised when a word in operator position is not AND, OR or WITH."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally qualified by ``WITH <exception>``."""

    license_id: str
    exception: Optional[str] = None

    def to_text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpr:
    left: "Node"
    right: "Node"

    def to_text(self) -> str:
        return f"({self.left.to_text()} AND {self.right.to_text()})"


@dataclass(frozen=True)
class OrExpr:
    left: "Node"
    right: "Node"

    def to_text(self) -> str:
        return f"({self.left.to_text()} OR {self.right.to_text()})"


Node = "LicenseRef | AndExpr | OrExpr"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped_len = len(text.rstrip())
    while pos < stripped_len:
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            bad = text[pos:].lstrip()[:1] or text[pos:pos + 1]
            raise SPDXExpressionError(
                f"unexpected character {bad!r} at position {pos}"
            )
        pos = match.end()
        if match.group("lparen"):
            tokens.append(("LPAREN", "("))
        elif match.group("rparen"):
            tokens.append(("RPAREN", ")"))
        else:
            tokens.append(("WORD", match.group("word")))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0
        self._text = text

    def _peek(self) -> Optional[tuple[str, str]]:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _next(self) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise SPDXExpressionError(
                f"unexpected end of expression {self._text!r}"
            )
        self._pos += 1
        return tok

    def parse(self) -> "Node":
        if not self._tokens:
            raise SPDXExpressionError("empty license expression")
        node = self._expression()
        tok = self._peek()
        if tok is not None:
            if tok[0] == "WORD":
                raise UnknownOperatorError(
                    f"unexpected token {tok[1]!r} in {self._text!r}"
                )
            raise SPDXExpressionError(
                f"unexpected {tok[1]!r} in {self._text!r}"
            )
        return node

    def _expression(self) -> "Node":
        node = self._and_expr()
        while self._is_word("OR"):
            self._next()
            node = OrExpr(node, self._and_expr())
        return node

    def _and_expr(self) -> "Node":
        node = self._with_expr()
        while self._is_word("AND"):
            self._next()
            node = AndExpr(node, self._with_expr())
        return node

    def _with_expr(self) -> "Node":
        tok = self._peek()
        if tok is not None and tok[0] == "LPAREN":
            self._next()
            node = self._expression()
            closing = self._peek()
            if closing is None or closing[0] != "RPAREN":
                raise SPDXExpressionError(
                    f"missing ')' in {self._text!r}"
                )
            self._next()
            if self._is_word("WITH"):
                raise SPDXExpressionError(
                    "WITH may only follow a single license id, not a "
                    f"parenthesised expression in {self._text!r}"
                )
            return node
        license_id = self._license_word()
        if self._is_word("WITH"):
            self._next()
            exception = self._license_word()
            return LicenseRef(license_id, exception)
        return LicenseRef(license_id)

    def _license_word(self) -> str:
        tok = self._next()
        if tok[0] != "WORD":
            raise SPDXExpressionError(
                f"expected a license id, found {tok[1]!r} in {self._text!r}"
            )
        word = tok[1]
        if word.upper() in _OPERATORS:
            raise SPDXExpressionError(
                f"expected a license id, found operator {word!r} "
                f"in {self._text!r}"
            )
        return word

    def _is_word(self, op: str) -> bool:
        tok = self._peek()
        return tok is not None and tok[0] == "WORD" and tok[1] == op


def parse_spdx_expression(text: str) -> "Node":
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXExpressionError` on malformed input and
    :class:`UnknownOperatorError` on unknown operator words.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError(
            f"license expression must be a string, not {type(text).__name__}"
        )
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return identifier.strip().casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Ids are compared case-insensitively.  ``WITH`` terms may be listed as
    ``"<id> WITH <exception>"``.
    """

    allowed: frozenset = frozenset()
    denied: frozenset = frozenset()
    review: frozenset = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise_set(self.allowed))
        object.__setattr__(self, "denied", _normalise_set(self.denied))
        object.__setattr__(self, "review", _normalise_set(self.review))

    def decide_name(self, name: str) -> tuple[str, str]:
        """Decide one license name (id or ``id WITH exception``).

        Returns ``(decision, reason)``.  Denylist beats review list, which
        beats allowlist; a name on no list is denied.
        """
        key = _norm(name)
        if key in self.denied:
            return DENY, f"{name} is on the denylist"
        if key in self.review:
            return REVIEW, f"{name} is on the copyleft review list"
        if key in self.allowed:
            return ALLOW, f"{name} is on the allowlist"
        return DENY, f"{name} is not on any license list"

    def decide_ref(self, ref: LicenseRef) -> tuple[str, str]:
        if ref.exception is not None:
            whole = f"{ref.license_id} WITH {ref.exception}"
            key = _norm(whole)
            if key in self.denied or key in self.review or key in self.allowed:
                return self.decide_name(whole)
        return self.decide_name(ref.license_id)


def _normalise_set(values: Iterable[str]) -> frozenset:
    out = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError("license ids must be strings")
        collapsed = " ".join(value.split())
        out.add(_norm(collapsed))
    return frozenset(out)


@dataclass(frozen=True)
class Evaluation:
    """Result of evaluating one expression: decision plus explanation."""

    expression: str
    decision: str
    reasons: tuple = ()


def _combine(op: str, left: tuple, right: tuple) -> tuple:
    ldec, lreasons = left
    rdec, rreasons = right
    if op == "OR":
        dec = ldec if _SEVERITY[ldec] <= _SEVERITY[rdec] else rdec
    else:
        dec = ldec if _SEVERITY[ldec] >= _SEVERITY[rdec] else rdec
    return dec, lreasons + rreasons


def _eval_node(node: "Node", policy: LicensePolicy) -> tuple:
    if isinstance(node, LicenseRef):
        dec, reason = policy.decide_ref(node)
        return dec, (f"{node.to_text()}: {reason}",)
    if isinstance(node, AndExpr):
        return _combine(
            "AND",
            _eval_node(node.left, policy),
            _eval_node(node.right, policy),
        )
    if isinstance(node, OrExpr):
        return _combine(
            "OR",
            _eval_node(node.left, policy),
            _eval_node(node.right, policy),
        )
    raise SPDXExpressionError(f"unknown expression node {node!r}")


def evaluate_expression(text: str, policy: LicensePolicy) -> Evaluation:
    """Parse and evaluate one SPDX expression against ``policy``.

    Raises :class:`SPDXExpressionError` if the expression is malformed.
    """
    node = parse_spdx_expression(text)
    dec, reasons = _eval_node(node, policy)
    return Evaluation(expression=text, decision=dec, reasons=tuple(reasons))


# ---------------------------------------------------------------------------
# Component inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str] = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Optional[str]
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    """Per-component decisions.  ``passed`` only if every component is allowed."""

    decisions: tuple = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component.  Never raises for bad license data."""
    raw = component.license
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(
            component.name, raw, DENY, "license is missing"
        )
    try:
        result = evaluate_expression(raw.strip(), policy)
    except SPDXExpressionError as exc:
        return ComponentDecision(
            component.name, raw, DENY, f"malformed license expression: {exc}"
        )
    return ComponentDecision(
        component.name, raw, result.decision, "; ".join(result.reasons)
    )


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy
) -> GateResult:
    """Judge every component; the gate passes only if all are allowed."""
    return GateResult(
        decisions=tuple(evaluate_component(c, policy) for c in components)
    )

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_spdx` turns an SPDX license expression (``MIT``,
``AGPL-3.0-only OR WTFPL``, ``GPL-2.0-only WITH Classpath-exception-2.0``,
nested parentheses) into a small AST using a recursive-descent parser.
Malformed input and unknown operators raise :class:`SpdxError`; callers
never receive a partially parsed expression.

:class:`LicensePolicy` holds three lists of license identifiers: ``allowed``,
``denied`` and ``review`` (copyleft review).  Each license term is decided
on its own first:

- a term named on the denylist, or on no list at all, is ``deny``;
- a term on the review list is ``review``;
- a term on the allowlist is ``allow``;
- if several lists name the same term, the denylist wins, then review.

A ``WITH`` term is looked up as a whole (``GPL-2.0-only WITH
Classpath-exception-2.0``) before its license alone, so a policy can allow
that exact combination while denying ``GPL-2.0-only``.  Identifiers match
case-insensitively.

Terms are then combined: ``OR`` takes the best decision of its operands
(the consumer may choose), ``AND`` takes the worst (all operands apply).
``allow`` < ``review`` < ``deny``.

:func:`evaluate_inventory` judges each component separately.  A component
whose license is missing or malformed is denied with a reason, and the
remaining components are still judged.  The gate passes only if every
component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxError",
    "LicenseRef",
    "Compound",
    "LicensePolicy",
    "TermDecision",
    "ComponentDecision",
    "InventoryReport",
    "parse_spdx",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_WORD_RE = re.compile(r"[A-Za-z0-9.\-_:]+")
_WHITESPACE_RE = re.compile(r"\s+")


class SpdxError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally ``+`` and/or ``WITH`` an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def text(self) -> str:
        """Canonical text of the term as written (identifier case preserved)."""
        out = self.license_id + ("+" if self.or_later else "")
        if self.exception is not None:
            out += f" WITH {self.exception}"
        return out


@dataclass(frozen=True)
class Compound:
    """A binary ``AND`` or ``OR`` node."""

    operator: str  # "AND" or "OR"
    left: LicenseRef | Compound
    right: LicenseRef | Compound


Node = LicenseRef | Compound


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "OP", "PLUS", "LPAREN", "RPAREN"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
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
        elif ch == "+":
            tokens.append(_Token("PLUS", ch, i))
            i += 1
        else:
            m = _WORD_RE.match(text, i)
            if m is None:
                raise SpdxError(f"unexpected character {ch!r} at position {i}")
            word = m.group(0)
            if word.upper() in _OPERATORS:
                tokens.append(_Token("OP", word.upper(), i))
            else:
                tokens.append(_Token("ID", word, i))
            i = m.end()
    return tokens


class _Parser:
    """Grammar::

        expr     := and_expr ( "OR" and_expr )*
        and_expr := with_expr ( "AND" with_expr )*
        with_expr := atom ( "WITH" EXCEPTION_ID )?
        atom     := LICENSE_ID "+"? | "(" expr ")"
    """

    def __init__(self, tokens: list[_Token], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _fail(self, message: str) -> SpdxError:
        return SpdxError(f"{message} in {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID":
                raise self._fail(f"unknown operator {tok.value!r} at position {tok.pos}")
            raise self._fail(f"unexpected {tok.value!r} at position {tok.pos}")
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok.kind == "OP" and tok.value == "OR":
            self._advance()
            node = Compound("OR", node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while (tok := self._peek()) is not None and tok.kind == "OP" and tok.value == "AND":
            self._advance()
            node = Compound("AND", node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "LPAREN":
            return self._atom()
        ref = self._license_ref()
        nxt = self._peek()
        if nxt is not None and nxt.kind == "OP" and nxt.value == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise self._fail("WITH must be followed by an exception identifier")
            self._advance()
            if ref.or_later:
                raise self._fail("'+' cannot be combined with WITH")
            ref = LicenseRef(ref.license_id, False, exc.value)
        return ref

    def _atom(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise self._fail("unexpected end of expression")
        if tok.kind == "LPAREN":
            self._advance()
            node = self._expr()
            close = self._peek()
            if close is None or close.kind != "RPAREN":
                raise self._fail(f"missing ')' for '(' at position {tok.pos}")
            self._advance()
            return node
        if tok.kind == "OP":
            raise self._fail(f"unexpected operator {tok.value!r} at position {tok.pos}")
        if tok.kind == "RPAREN":
            raise self._fail(f"unexpected ')' at position {tok.pos}")
        if tok.kind == "PLUS":
            raise self._fail(f"unexpected '+' at position {tok.pos}")
        return self._license_ref()

    def _license_ref(self) -> LicenseRef:
        tok = self._peek()
        if tok is None:
            raise self._fail("unexpected end of expression")
        if tok.kind != "ID":
            if tok.kind == "OP":
                raise self._fail(f"unexpected operator {tok.value!r} at position {tok.pos}")
            raise self._fail(f"expected a license identifier at position {tok.pos}")
        self._advance()
        or_later = False
        nxt = self._peek()
        if nxt is not None and nxt.kind == "PLUS":
            self._advance()
            or_later = True
        return LicenseRef(tok.value, or_later, None)


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxError` for any malformed input, including unknown
    operators, unbalanced parentheses, dangling operators and non-string input.
    """
    if not isinstance(expression, str):
        raise SpdxError(f"license expression must be a string, not {type(expression).__name__}")
    if not expression.strip():
        raise SpdxError("empty license expression")
    return _Parser(_tokenize(expression), expression).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return _WHITESPACE_RE.sub(" ", identifier.strip()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license identifiers.

    Entries may be plain identifiers (``MIT``, ``GPL-2.0-only``) or whole
    ``WITH`` terms (``GPL-2.0-only WITH Classpath-exception-2.0``).
    Matching is case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in self.review))

    def decide_key(self, key: str) -> tuple[str, str] | None:
        """Decide one normalised key. Returns ``(decision, list_name)`` or ``None``."""
        if key in self.denied:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "copyleft review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TermDecision:
    """Decision for one license term (identifier, optionally with WITH)."""

    term: str
    decision: str
    reason: str


def _lookup_term(ref: LicenseRef, policy: LicensePolicy) -> TermDecision:
    keys: list[str] = [_norm(ref.text())]
    if ref.exception is not None:
        # Whole "ID WITH EXC" first, then the license alone.
        keys.append(_norm(ref.license_id + ("+" if ref.or_later else "")))
    seen: list[str] = []
    for key in keys:
        if key in seen:
            continue
        seen.append(key)
        hit = policy.decide_key(key)
        if hit is not None:
            decision, list_name = hit
            return TermDecision(ref.text(), decision, f"{key} is on the {list_name}")
    return TermDecision(ref.text(), DENY, f"{ref.text()} is not on any policy list")


def _evaluate(node: Node, policy: LicensePolicy, terms: list[TermDecision]) -> str:
    if isinstance(node, LicenseRef):
        term = _lookup_term(node, policy)
        terms.append(term)
        return term.decision
    left = _evaluate(node.left, policy, terms)
    right = _evaluate(node.right, policy, terms)
    if node.operator == "OR":
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, tuple[TermDecision, ...]]:
    """Evaluate an SPDX expression. Returns ``(decision, term_decisions)``.

    Raises :class:`SpdxError` if the expression is malformed.
    """
    terms: list[TermDecision] = []
    decision = _evaluate(parse_spdx(expression), policy, terms)
    return decision, tuple(terms)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license_expression: str | None
    decision: str
    reason: str
    terms: tuple[TermDecision, ...] = ()


def _component_fields(component: Any) -> tuple[str, str, Any]:
    if not isinstance(component, Mapping):
        return "<unnamed>", "", None
    name = component.get("name")
    version = component.get("version")
    return (
        str(name) if name is not None else "<unnamed>",
        str(version) if version is not None else "",
        component.get("license"),
    )


def evaluate_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component mapping (``name``, optional ``version``, ``license``).

    Missing, blank, non-string or malformed licenses are denied with a reason
    rather than raising.
    """
    name, version, raw = _component_fields(component)
    if not isinstance(component, Mapping):
        return ComponentDecision(name, version, None, DENY, "component is not a mapping")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(name, version, None, DENY, "license is missing")
    if not isinstance(raw, str):
        return ComponentDecision(name, version, None, DENY, "license must be a string")
    try:
        decision, terms = evaluate_expression(raw, policy)
    except SpdxError as exc:
        return ComponentDecision(name, version, raw, DENY, f"malformed license expression: {exc}")
    if decision == ALLOW:
        reason = "license expression satisfied by policy"
    else:
        reasons = [t.reason for t in terms if t.decision != ALLOW]
        reason = "; ".join(dict.fromkeys(reasons))
    return ComponentDecision(name, version, raw, decision, reason, terms)


@dataclass(frozen=True)
class InventoryReport:
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only if every component is ``allow``."""
        return all(c.decision == ALLOW for c in self.components)

    @property
    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision != ALLOW)


def evaluate_inventory(components: Iterable[Any], policy: LicensePolicy) -> InventoryReport:
    """Judge every component independently and return a gate report."""
    return InventoryReport(tuple(evaluate_component(c, policy) for c in components))

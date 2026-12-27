"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` parses an SPDX license expression with a
  recursive-descent parser supporting ``AND``, ``OR``, ``WITH`` and nested
  parentheses.  ``AND`` binds tighter than ``OR``; ``WITH`` binds tightest.
  Malformed expressions and unknown operators raise
  :class:`LicenseExpressionError` (fail-closed).
- :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Identifiers match case-insensitively.
- A single license is decided first: deny if it is on the denylist or on no
  list at all, review if it is on the review list, allow if it is on the
  allowlist (the denylist wins when several lists match).  A ``X WITH Y``
  term is looked up as a whole first; if no list names the whole, the license
  ``X`` alone decides.
- Decisions are combined by SPDX semantics: ``OR`` takes the best of its
  parts (allow > review > deny), ``AND`` takes the worst.
- :func:`evaluate_components` judges every component of an inventory.  A
  component whose license is missing or malformed is denied with a reason and
  the remaining components are still judged.  The gate passes only when every
  component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseNode",
    "License",
    "With",
    "And",
    "Or",
    "parse_expression",
    "LicensePolicy",
    "Evaluation",
    "evaluate_expression",
    "Component",
    "ComponentDecision",
    "GateResult",
    "evaluate_components",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Lower rank is better for the consumer.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with the ``+`` suffix."""

    id: str
    plus: bool = False

    def key(self) -> str:
        return self.id + ("+" if self.plus else "")


@dataclass(frozen=True)
class With:
    """``license WITH exception``."""

    license: License
    exception: str


@dataclass(frozen=True)
class And:
    left: "LicenseNode"
    right: "LicenseNode"


@dataclass(frozen=True)
class Or:
    left: "LicenseNode"
    right: "LicenseNode"


LicenseNode = Union[License, With, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------

_ID_RE = re.compile(r"[A-Za-z0-9.\-:]+")
_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "LPAREN", "RPAREN", "ID", "AND", "OR", "WITH", "END"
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
        else:
            m = _ID_RE.match(text, i)
            if m is None:
                raise LicenseExpressionError(
                    f"unexpected character {ch!r} at position {i}"
                )
            word = m.group(0)
            end = m.end()
            # A trailing '+' ("or later") belongs to the identifier.
            if end < n and text[end] == "+":
                word += "+"
                end += 1
            if word in _OPERATORS:
                tokens.append(_Token(word, word, i))
            elif word.endswith("+") and word[:-1] in _OPERATORS:
                raise LicenseExpressionError(
                    f"operator {word[:-1]!r} cannot take a '+' suffix"
                )
            else:
                tokens.append(_Token("ID", word, i))
            i = end
    tokens.append(_Token("END", "", n))
    return tokens


class _Parser:
    """Grammar::

        expr    := and_expr ( "OR" and_expr )*
        and_expr := with_expr ( "AND" with_expr )*
        with_expr := primary ( "WITH" ID )?
        primary := "(" expr ")" | ID
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._i = 0

    def _peek(self) -> _Token:
        return self._tokens[self._i]

    def _advance(self) -> _Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._text!r}")

    def parse(self) -> LicenseNode:
        if self._peek().kind == "END":
            raise self._error("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok.kind == "END":
            return node
        if tok.kind == "ID":
            raise self._error(f"unknown operator {tok.value!r}")
        if tok.kind == "RPAREN":
            raise self._error(f"unbalanced ')' at position {tok.pos}")
        raise self._error(f"unexpected {tok.value!r} at position {tok.pos}")

    def _expr(self) -> LicenseNode:
        node = self._and_expr()
        while self._peek().kind == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> LicenseNode:
        node = self._with_expr()
        while self._peek().kind == "AND":
            self._advance()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> LicenseNode:
        node = self._primary()
        if self._peek().kind == "WITH":
            self._advance()
            tok = self._peek()
            if tok.kind != "ID":
                raise self._error("expected exception identifier after WITH")
            self._advance()
            if tok.value.endswith("+"):
                raise self._error("exception identifier cannot have '+'")
            if not isinstance(node, License):
                raise self._error("WITH must follow a license identifier")
            node = With(node, tok.value)
        return node

    def _primary(self) -> LicenseNode:
        tok = self._peek()
        if tok.kind == "LPAREN":
            self._advance()
            if self._peek().kind == "RPAREN":
                raise self._error("empty parentheses")
            node = self._expr()
            closing = self._peek()
            if closing.kind != "RPAREN":
                raise self._error(f"missing ')' before position {closing.pos}")
            self._advance()
            return node
        if tok.kind == "ID":
            self._advance()
            if tok.value.endswith("+"):
                return License(tok.value[:-1], plus=True)
            return License(tok.value)
        if tok.kind == "END":
            raise self._error("unexpected end of expression")
        if tok.kind == "RPAREN":
            raise self._error(f"unexpected ')' at position {tok.pos}")
        raise self._error(f"expected license identifier, got {tok.value!r} at position {tok.pos}")


def parse_expression(text: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists.  Matching is case-insensitive.

    Entries may be plain identifiers (``MIT``, ``GPL-2.0-only+``) or whole
    ``X WITH Y`` terms (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in self.review))

    def lists_naming(self, key: str) -> set[str]:
        """Names the lists that contain ``key`` (``deny``/``review``/``allow``)."""
        k = _norm(key)
        found: set[str] = set()
        if k in self.denied:
            found.add(DENY)
        if k in self.review:
            found.add(REVIEW)
        if k in self.allowed:
            found.add(ALLOW)
        return found

    def decide_term(self, key: str) -> tuple[str, str]:
        """Decide one identifier or whole ``X WITH Y`` term, returning (decision, reason)."""
        found = self.lists_naming(key)
        if DENY in found:
            return DENY, f"{key} is on the denylist"
        if not found:
            return DENY, f"{key} is not on any policy list"
        if REVIEW in found:
            return REVIEW, f"{key} is on the copyleft review list"
        return ALLOW, f"{key} is on the allowlist"


@dataclass(frozen=True)
class Evaluation:
    decision: str
    reasons: tuple[str, ...]


def _evaluate_node(node: LicenseNode, policy: LicensePolicy) -> tuple[str, list[str]]:
    if isinstance(node, License):
        decision, reason = policy.decide_term(node.key())
        return decision, [reason]
    if isinstance(node, With):
        whole = f"{node.license.key()} WITH {node.exception}"
        if policy.lists_naming(whole):
            decision, reason = policy.decide_term(whole)
            return decision, [reason]
        # No list names the whole term: the license alone decides.
        decision, reason = policy.decide_term(node.license.key())
        return decision, [reason]
    left_d, left_r = _evaluate_node(node.left, policy)
    right_d, right_r = _evaluate_node(node.right, policy)
    if isinstance(node, Or):
        # OR: the consumer picks the best option.
        decision = min(left_d, right_d, key=_RANK.__getitem__)
    elif isinstance(node, And):
        # AND: all parts apply, so the worst one counts.
        decision = max(left_d, right_d, key=_RANK.__getitem__)
    else:  # pragma: no cover - parser only produces the node types above
        raise LicenseExpressionError(f"unknown node {type(node).__name__}")
    return decision, left_r + right_r


def evaluate_expression(text: str, policy: LicensePolicy) -> Evaluation:
    """Parse and judge a license expression.  Raises on malformed input."""
    node = parse_expression(text)
    decision, reasons = _evaluate_node(node, policy)
    return Evaluation(decision, tuple(reasons))


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None
    version: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]
    passed: bool

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def _coerce_component(item: Component | Mapping[str, object]) -> Component:
    if isinstance(item, Component):
        return item
    return Component(
        name=str(item.get("name", "")),
        license=item.get("license"),  # type: ignore[arg-type]
        version=item.get("version"),  # type: ignore[arg-type]
    )


def evaluate_components(
    components: Iterable[Component | Mapping[str, object]],
    policy: LicensePolicy,
) -> GateResult:
    """Judge every component.  The gate passes only if all are allowed.

    A missing or malformed license denies that component with a reason; the
    other components are still judged.
    """
    results: list[ComponentDecision] = []
    for raw in components:
        comp = _coerce_component(raw)
        lic = comp.license
        if lic is None or (isinstance(lic, str) and not lic.strip()):
            decision, reason = DENY, "license is missing"
        else:
            try:
                ev = evaluate_expression(lic, policy)
                decision, reason = ev.decision, "; ".join(ev.reasons)
            except LicenseExpressionError as exc:
                decision, reason = DENY, f"malformed license expression: {exc}"
        results.append(
            ComponentDecision(
                name=comp.name,
                version=comp.version,
                license=lic if isinstance(lic, str) else None,
                decision=decision,
                reason=reason,
            )
        )
    passed = all(d.decision == ALLOW for d in results)
    return GateResult(decisions=tuple(results), passed=passed)

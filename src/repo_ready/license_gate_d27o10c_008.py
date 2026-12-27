"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into a small AST using a recursive-descent parser.
  Malformed expressions and unknown operators raise
  :class:`LicenseExpressionError`.
- :func:`evaluate_expression` decides each license term first (deny, review or
  allow) and then combines the terms: ``OR`` keeps the best verdict of its
  operands and ``AND`` the worst.  ``AND`` binds tighter than ``OR``.
- :class:`LicensePolicy` holds three lists (allowed, denied, copyleft review).
  Every term is decided as follows: a term on the denylist is denied, a term on
  the review list needs review, a term on the allowlist is allowed, and a term
  on no list is denied.  If several lists name a term the denylist wins.
- ``LICENSE WITH EXCEPTION`` is first looked up as a whole (for example
  ``GPL-2.0-only WITH Classpath-exception-2.0``); if no list names the whole,
  the license id alone decides.
- Identifiers match case-insensitively.
- :func:`evaluate_inventory` judges every component.  A component whose license
  is missing or malformed is denied with a reason and the other components are
  still judged.  :func:`gate_inventory` reports ``passed`` only when every
  component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateResult",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "TermDecision",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "gate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
Verdict = str

#: Severity order used to combine verdicts: lower is better.
_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_WORD_RE = re.compile(r"[A-Za-z0-9.\-:]+\+?")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A license id, optionally qualified with ``WITH <exception>``."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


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
# Parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "ID", "AND", "OR", "WITH"
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == "(" or c == ")":
            tokens.append(_Token(c, c, i))
            i += 1
        else:
            match = _WORD_RE.match(text, i)
            if match is None:
                raise LicenseExpressionError(
                    f"invalid character {c!r} at position {i} in {text!r}"
                )
            word = match.group()
            kind = word if word in _OPERATORS else "ID"
            tokens.append(_Token(kind, word, i))
            i = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser.

    ::

        expr  := and ( OR and )*
        and   := with ( AND with )*
        with  := atom ( WITH ID )?      # WITH applies to a bare license id
        atom  := ID | '(' expr ')'
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr()
        if self._pos < len(self._tokens):
            tok = self._tokens[self._pos]
            if tok.kind == "ID":
                raise LicenseExpressionError(
                    f"unknown operator {tok.text!r} at position {tok.pos} in {self._text!r}"
                )
            raise LicenseExpressionError(
                f"unexpected {tok.text!r} at position {tok.pos} in {self._text!r}"
            )
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _error_at_end(self, expected: str) -> LicenseExpressionError:
        return LicenseExpressionError(
            f"unexpected end of expression, expected {expected} in {self._text!r}"
        )

    def _expr(self) -> Node:
        node = self._and()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "(":
            return self._atom()
        node = self._atom()
        assert isinstance(node, License)
        if (tok := self._peek()) is not None and tok.kind == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None:
                raise self._error_at_end("exception id after WITH")
            if exc.kind != "ID":
                raise LicenseExpressionError(
                    f"expected exception id after WITH at position {exc.pos} in {self._text!r}"
                )
            self._advance()
            return License(node.license_id, exc.text)
        return node

    def _atom(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise self._error_at_end("license id or '('")
        if tok.kind == "ID":
            self._advance()
            return License(tok.text)
        if tok.kind == "(":
            self._advance()
            node = self._expr()
            close = self._peek()
            if close is None:
                raise self._error_at_end("')'")
            if close.kind != ")":
                raise LicenseExpressionError(
                    f"expected ')' at position {close.pos} but found {close.text!r} in {self._text!r}"
                )
            self._advance()
            return node
        raise LicenseExpressionError(
            f"expected license id or '(' at position {tok.pos} but found {tok.text!r} in {self._text!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input, including
    unknown operators, unbalanced parentheses and a dangling ``WITH``.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(entry: str) -> str:
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"policy entries must be non-empty strings, got {entry!r}")
    return " ".join(entry.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review license lists.

    Entries are license ids (``MIT``) or whole ``LICENSE WITH EXCEPTION``
    strings.  Matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(e) for e in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(e) for e in self.denied))
        object.__setattr__(self, "review", frozenset(_norm(e) for e in self.review))

    def decide_name(self, key: str) -> tuple[Verdict, str] | None:
        """Decide a single normalised name, or return ``None`` if on no list."""
        if key in self.denied:
            return DENY, "on denylist"
        if key in self.review:
            return REVIEW, "on copyleft review list"
        if key in self.allowed:
            return ALLOW, "on allowlist"
        return None


@dataclass(frozen=True)
class TermDecision:
    """Verdict for one license term (``id`` or ``id WITH exception``)."""

    term: str
    verdict: Verdict
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    verdict: Verdict
    reason: str
    terms: tuple[TermDecision, ...] = field(default=())


def _decide_term(lic: License, policy: LicensePolicy) -> TermDecision:
    if lic.exception is not None:
        whole = policy.decide_name(_norm(str(lic)))
        if whole is not None:
            return TermDecision(str(lic), whole[0], f"{whole[1]} (whole expression)")
    base = policy.decide_name(_norm(lic.license_id))
    if base is None:
        return TermDecision(str(lic), DENY, "not on any policy list")
    return TermDecision(str(lic), base[0], base[1])


def _combine(node: Node, policy: LicensePolicy, terms: list[TermDecision]) -> Verdict:
    if isinstance(node, License):
        term = _decide_term(node, policy)
        terms.append(term)
        return term.verdict
    left = _combine(node.left, policy, terms)
    right = _combine(node.right, policy, terms)
    if isinstance(node, Or):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and judge an expression.  Raises :class:`LicenseExpressionError`."""
    node = parse_expression(expression)
    terms: list[TermDecision] = []
    verdict = _combine(node, policy, terms)
    reason = "; ".join(f"{t.term}: {t.verdict} ({t.reason})" for t in terms)
    return ExpressionDecision(expression, verdict, reason, tuple(terms))


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    verdict: Verdict
    reason: str


@dataclass(frozen=True)
class GateResult:
    passed: bool
    decisions: tuple[ComponentDecision, ...]

    def by_verdict(self, verdict: Verdict) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == verdict)


def _judge_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    name = component.get("name")
    name = name if isinstance(name, str) else ""
    version = component.get("version")
    version = version if version is None or isinstance(version, str) else str(version)
    lic = component.get("license")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(name, version, lic, DENY, "missing license")
    try:
        result = evaluate_expression(lic, policy) if isinstance(lic, str) else None
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, lic, DENY, f"malformed license: {exc}")
    if result is None:
        return ComponentDecision(name, version, lic, DENY, "malformed license: not a string")
    return ComponentDecision(name, version, lic, result.verdict, result.reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> tuple[ComponentDecision, ...]:
    """Judge every component (mappings with ``name``, ``version``, ``license``).

    A component with a missing or malformed license is denied with a reason;
    the remaining components are still judged.
    """
    return tuple(_judge_component(c, policy) for c in components)


def gate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateResult:
    """Evaluate an inventory; ``passed`` is true only if every component is allowed."""
    decisions = evaluate_inventory(components, policy)
    return GateResult(passed=all(d.verdict == ALLOW for d in decisions), decisions=decisions)

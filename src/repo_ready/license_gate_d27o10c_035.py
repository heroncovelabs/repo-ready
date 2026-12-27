"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id ["+"]

``AND`` binds tighter than ``OR``; parentheses group.  ``WITH`` may only follow
a simple license identifier.  Malformed input raises
:class:`LicenseSyntaxError`; unknown operators raise
:class:`UnknownOperatorError` (both subclasses of :class:`LicenseExpressionError`).

Policy evaluation (see :class:`LicensePolicy`):

- every single license is decided first: ``deny`` if it is on the denied list
  or on no list at all, ``review`` if it is on the copyleft review list,
  ``allow`` if it is on the allowed list (the denied list wins over the others);
- a ``LICENSE WITH EXCEPTION`` term is looked up as a whole first; if no list
  names the whole, the license alone decides;
- ``OR`` takes the best verdict of its operands, ``AND`` the worst.

:func:`evaluate_inventory` decides every component of an inventory.  A component
whose license is missing or malformed is denied with a reason; the other
components are still judged.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_MAX_DEPTH = 64
_WORD_RE = re.compile(r"[A-Za-z0-9.\-:+]+")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-:]*\+?$")
_EXC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-:]*$")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


class LicenseExpressionError(ValueError):
    """Base class for every error raised while parsing an SPDX expression."""


class LicenseSyntaxError(LicenseExpressionError):
    """The expression is malformed (bad tokens, unbalanced parentheses, ...)."""


class UnknownOperatorError(LicenseExpressionError):
    """An operator other than AND, OR or WITH appears where one is expected."""


# ---------------------------------------------------------------- AST nodes


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``+`` suffix and an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def text(self) -> str:
        base = self.license_id + ("+" if self.or_later else "")
        if self.exception is not None:
            return f"{base} WITH {self.exception}"
        return base


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


# ------------------------------------------------------------------ parser


def _tokenize(text: str) -> list[tuple[str, str, int]]:
    """Return ``(kind, value, position)`` tokens; kind is ``(``, ``)``, ``op`` or ``id``."""
    tokens: list[tuple[str, str, int]] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char in "()":
            tokens.append((char, char, pos))
            pos += 1
        else:
            match = _WORD_RE.match(text, pos)
            if match is None:
                raise LicenseSyntaxError(f"unexpected character {char!r} at position {pos}")
            word = match.group(0)
            kind = "op" if word.upper() in _OPERATORS else "id"
            tokens.append((kind, word.upper() if kind == "op" else word, pos))
            pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.index = 0
        self.depth = 0

    def _peek(self) -> tuple[str, str, int] | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _take(self) -> tuple[str, str, int]:
        token = self._peek()
        if token is None:
            raise LicenseSyntaxError(f"unexpected end of expression {self.text!r}")
        self.index += 1
        return token

    def _describe(self, token: tuple[str, str, int]) -> str:
        return f"{token[1]!r} at position {token[2]}"

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseSyntaxError("empty license expression")
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            if leftover[0] == "id":
                raise UnknownOperatorError(
                    f"unknown operator {leftover[1]!r} at position {leftover[2]}"
                )
            raise LicenseSyntaxError(f"unexpected {self._describe(leftover)}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while (token := self._peek()) is not None and token[:2] == ("op", "OR"):
            self._take()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while (token := self._peek()) is not None and token[:2] == ("op", "AND"):
            self._take()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._peek()
        if token is not None and token[0] == "id":
            self._take()
            if not _ID_RE.match(token[1]):
                raise LicenseSyntaxError(f"malformed license id {self._describe(token)}")
            or_later = token[1].endswith("+")
            license_id = token[1][:-1] if or_later else token[1]
            nxt = self._peek()
            if nxt is not None and nxt[:2] == ("op", "WITH"):
                self._take()
                exc = self._take()
                if exc[0] != "id" or not _EXC_RE.match(exc[1]):
                    raise LicenseSyntaxError(
                        f"expected exception id after WITH, got {self._describe(exc)}"
                    )
                return License(license_id, or_later, exc[1])
            return License(license_id, or_later, None)
        return self._primary()

    def _primary(self) -> Node:
        token = self._take()
        if token[0] != "(":
            raise LicenseSyntaxError(f"expected license id or '(', got {self._describe(token)}")
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise LicenseSyntaxError(f"expression nested deeper than {_MAX_DEPTH} levels")
        node = self._expression()
        closing = self._take()
        if closing[0] != ")":
            raise LicenseSyntaxError(f"expected ')', got {self._describe(closing)}")
        self.depth -= 1
        return node


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operators.
    """
    if not isinstance(text, str):
        raise LicenseSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# ------------------------------------------------------------------ policy


def _key(value: str) -> str:
    return " ".join(value.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review license lists (case-insensitive)."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", frozenset(_key(x) for x in allowed))
        object.__setattr__(self, "denied", frozenset(_key(x) for x in denied))
        object.__setattr__(self, "copyleft_review", frozenset(_key(x) for x in copyleft_review))

    def listed_verdict(self, key: str) -> str | None:
        """Verdict of a single identifier or ``ID WITH EXC`` string, or None if on no list."""
        key = _key(key)
        if key in self.denied:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class LeafDecision:
    text: str
    verdict: str
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    verdict: str
    leaves: tuple[LeafDecision, ...] = field(default=())


def _decide_leaf(lic: License, policy: LicensePolicy) -> LeafDecision:
    base = lic.license_id + ("+" if lic.or_later else "")
    if lic.exception is not None:
        whole = lic.text()
        verdict = policy.listed_verdict(whole)
        if verdict is not None:
            return LeafDecision(whole, verdict, f"listed as a whole: {whole}")
    verdict = policy.listed_verdict(base)
    if verdict is None:
        return LeafDecision(lic.text(), DENY, f"license {base} is on no policy list")
    if verdict == DENY:
        reason = f"license {base} is denied"
    elif verdict == REVIEW:
        reason = f"license {base} needs copyleft review"
    else:
        reason = f"license {base} is allowed"
    return LeafDecision(lic.text(), verdict, reason)


def _evaluate(node: Node, policy: LicensePolicy, leaves: list[LeafDecision]) -> str:
    if isinstance(node, License):
        leaf = _decide_leaf(node, policy)
        leaves.append(leaf)
        return leaf.verdict
    left = _evaluate(node.left, policy, leaves)
    right = _evaluate(node.right, policy, leaves)
    if isinstance(node, Or):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and decide one SPDX expression.  Raises on malformed input."""
    node = parse_spdx_expression(text)
    leaves: list[LeafDecision] = []
    verdict = _evaluate(node, policy, leaves)
    return ExpressionDecision(text, verdict, tuple(leaves))


# ------------------------------------------------------------ inventory gate


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: Any
    verdict: str
    reason: str


@dataclass(frozen=True)
class LicenseGateResult:
    passed: bool
    decisions: tuple[ComponentDecision, ...]

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == verdict)


def _decide_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision("", "", None, DENY, "malformed component: not a mapping")
    name = component.get("name")
    name = name if isinstance(name, str) else ""
    version = component.get("version")
    version = version if isinstance(version, str) else ""
    expr = component.get("license")
    if expr is None or (isinstance(expr, str) and not expr.strip()):
        return ComponentDecision(name, version, expr, DENY, "license is missing")
    try:
        decision = evaluate_expression(expr, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, expr, DENY, f"malformed license: {exc}")
    reasons = "; ".join(leaf.reason for leaf in decision.leaves)
    return ComponentDecision(name, version, expr, decision.verdict, reasons)


def evaluate_inventory(components: Iterable[Any], policy: LicensePolicy) -> LicenseGateResult:
    """Decide every component.  The gate passes only if all components are ``allow``.

    ``deny`` and ``review`` verdicts both fail the gate; review items are
    reported so a human can clear them.
    """
    decisions = tuple(_decide_component(c, policy) for c in components)
    passed = all(d.verdict == ALLOW for d in decisions)
    return LicenseGateResult(passed, decisions)


__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "And",
    "Or",
    "License",
    "LicenseExpressionError",
    "LicenseSyntaxError",
    "UnknownOperatorError",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "ComponentDecision",
    "LicenseGateResult",
    "parse_spdx_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

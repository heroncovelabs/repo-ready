"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the SPDX
precedence ``WITH`` > ``AND`` > ``OR`` and parentheses for grouping::

    expr        := and_expr ( "OR" and_expr )*
    and_expr    := with_expr ( "AND" with_expr )*
    with_expr   := primary ( "WITH" exception_id )?
    primary     := "(" expr ")" | license_id "+"?

Operators are matched case-insensitively.  Anything the grammar does not
accept (unknown operators, unbalanced parentheses, dangling operators,
malformed identifiers, excessive nesting) raises :class:`LicenseExpressionError`.

Policy decisions are three-valued and ordered ``allow < review < deny``:

- A single license is decided first.  The denylist wins over the review list,
  which wins over the allowlist; a license on no list is denied.
- A ``LICENSE WITH EXCEPTION`` term is looked up as a whole first.  If the
  whole term is on a list, that list decides; otherwise the bare license
  decides.
- ``OR`` takes the best (least restrictive) verdict of its operands and
  ``AND`` takes the worst (most restrictive) one.

Identifiers are matched case-insensitively.  :func:`evaluate_components`
judges every component of an inventory; a component whose license is missing
or malformed is denied with a reason and the remaining components are still
judged.  The gate passes only when every component is ``allow``.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "Verdict",
    "LicenseExpressionError",
    "License",
    "And",
    "Or",
    "Node",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_components",
]

MAX_DEPTH = 64

_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-_:]*\+?$")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class Verdict(enum.IntEnum):
    """Policy verdict; a larger value is more restrictive."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.name.lower()


ALLOW = Verdict.ALLOW
REVIEW = Verdict.REVIEW
DENY = Verdict.DENY


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A license id, optionally with a ``+`` suffix and a ``WITH`` exception."""

    identifier: str
    or_later: bool = False
    exception: str | None = None

    def text(self) -> str:
        out = self.identifier + ("+" if self.or_later else "")
        if self.exception is not None:
            out += " WITH " + self.exception
        return out


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH", "ID"
    value: str


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(_Token(ch, ch))
            i += 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            word = text[i:j]
            i = j
            upper = word.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper, word))
            elif _IDENT_RE.match(word):
                tokens.append(_Token("ID", word))
            else:
                raise LicenseExpressionError(f"malformed license identifier {word!r}")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return tok

    def _enter(self) -> None:
        self._depth += 1
        if self._depth > MAX_DEPTH:
            raise LicenseExpressionError(
                f"expression nesting exceeds {MAX_DEPTH} levels"
            )

    def _leave(self) -> None:
        self._depth -= 1

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            if tok.kind == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(
                f"unexpected token {tok.value!r} in {self._text!r}"
                " (expected AND, OR, WITH or end of expression)"
            )
        return node

    def _expr(self) -> Node:
        self._enter()
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._next()
            node = Or(node, self._and_expr())
        self._leave()
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._next()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        primary = self._primary()
        tok = self._peek()
        if tok is None or tok.kind != "WITH":
            return primary
        if not isinstance(primary, License) or primary.exception is not None:
            raise LicenseExpressionError(
                f"WITH must follow a simple license id in {self._text!r}"
            )
        self._next()
        exc = self._next()
        if exc.kind != "ID" or exc.value.endswith("+"):
            raise LicenseExpressionError(
                f"expected exception id after WITH, got {exc.value!r}"
            )
        return License(primary.identifier, primary.or_later, exc.value)

    def _primary(self) -> Node:
        tok = self._next()
        if tok.kind == "(":
            self._enter()
            node = self._expr()
            close = self._peek()
            if close is None or close.kind != ")":
                raise LicenseExpressionError(f"missing ')' in {self._text!r}")
            self._next()
            self._leave()
            return node
        if tok.kind == "ID":
            or_later = tok.value.endswith("+")
            identifier = tok.value[:-1] if or_later else tok.value
            return License(identifier, or_later)
        if tok.kind == ")":
            raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
        raise LicenseExpressionError(
            f"expected license id or '(', got {tok.value!r} in {self._text!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any syntax error.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(ident: str) -> str:
    return ident.strip().upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Ids are compared case-insensitively.  Entries may be a bare license id
    (``GPL-2.0-only``) or a whole ``LICENSE WITH EXCEPTION`` term.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(
            self, "copyleft_review", frozenset(_norm(x) for x in self.copyleft_review)
        )

    def decide_id(self, key: str) -> Verdict | None:
        """Verdict of a single id, or ``None`` if no list names it."""
        k = _norm(key)
        if k in self.denied:
            return DENY
        if k in self.copyleft_review:
            return REVIEW
        if k in self.allowed:
            return ALLOW
        return None

    def decide_license(self, lic: License) -> Verdict:
        """Verdict of one license term (``ID``, ``ID+`` or ``ID WITH EXC``)."""
        if lic.exception is not None:
            whole = self.decide_id(lic.text())
            if whole is not None:
                return whole
        base = lic.identifier + ("+" if lic.or_later else "")
        verdict = self.decide_id(base)
        if verdict is None and lic.or_later:
            verdict = self.decide_id(lic.identifier)
        return DENY if verdict is None else verdict


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, License):
        return policy.decide_license(node)
    if isinstance(node, Or):
        return min(_evaluate(node.left, policy), _evaluate(node.right, policy))
    if isinstance(node, And):
        return max(_evaluate(node.left, policy), _evaluate(node.right, policy))
    raise LicenseExpressionError(f"unknown expression node {node!r}")  # pragma: no cover


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Return the policy verdict for an expression (or a parsed AST).

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    verdict: Verdict
    reason: str

    @property
    def passed(self) -> bool:
        return self.verdict is ALLOW


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    def blocking(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = component.get("name")
    name_s = str(name) if name is not None else "<unnamed>"
    version = component.get("version")
    version_s = str(version) if version is not None else None
    raw = component.get("license")

    def deny(lic: str | None, reason: str) -> ComponentDecision:
        return ComponentDecision(name_s, version_s, lic, DENY, reason)

    if raw is None or not isinstance(raw, str) or not raw.strip():
        return deny(None, "license missing")
    try:
        node = parse_expression(raw)
    except LicenseExpressionError as exc:
        return deny(raw, f"malformed license: {exc}")
    verdict = _evaluate(node, policy)
    reason = {
        ALLOW: "license allowed by policy",
        REVIEW: "license requires copyleft review",
        DENY: "license denied by policy",
    }[verdict]
    return ComponentDecision(name_s, version_s, raw, verdict, reason)


def evaluate_components(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateResult:
    """Judge each component ``{name, version, license}`` against the policy.

    Every component is judged even when earlier ones fail.
    """
    return GateResult(
        tuple(_decide_component(c, policy) for c in components)
    )

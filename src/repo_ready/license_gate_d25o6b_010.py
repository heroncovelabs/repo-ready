"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser supporting
``AND``, ``OR``, ``WITH <exception>`` and nested parentheses.  Operator
precedence follows SPDX: ``WITH`` binds to a single license id, ``AND``
binds tighter than ``OR``.  Malformed input and unknown operators raise
:class:`SpdxSyntaxError` / :class:`UnknownOperatorError` (both subclasses of
:class:`SpdxError`); nothing is ever evaluated on a partial parse.

:class:`LicensePolicy` holds three lists of license ids: ``allowed``,
``denied`` and ``review`` (copyleft review).  Matching is case-insensitive.
Each license is decided on its own:

- a whole ``"<id> WITH <exception>"`` named in a list decides on its own
  (so a policy can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while
  denying ``GPL-2.0-only``);
- otherwise the license id alone decides;
- if several lists name the same entry the denylist wins, then review;
- a license on no list at all is denied.

Expressions are then combined: ``OR`` takes the best decision of its operands
(allow < review < deny) and ``AND`` the worst.

:func:`evaluate_inventory` judges every component of a dependency inventory.
A component whose license is missing, non-string or malformed is denied with
a reason, and the remaining components are still judged.  The report
``passed`` is true only when no component is denied *or* sent to review.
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
    "SpdxError",
    "SpdxSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "parse_expression",
    "LicensePolicy",
    "LicenseDecision",
    "ExpressionResult",
    "ComponentDecision",
    "PolicyReport",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_KEYWORDS = frozenset({"AND", "OR", "WITH"})
_LICENSE_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9.\-:]*)(\+?)")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*")


class SpdxError(ValueError):
    """Base class for SPDX expression and policy errors."""


class SpdxSyntaxError(SpdxError):
    """The expression is malformed (fail-closed; never partially evaluated)."""


class UnknownOperatorError(SpdxSyntaxError):
    """A word appears where an operator (AND, OR, WITH) is required."""


@dataclass(frozen=True)
class License:
    """A simple license id, optionally ``+`` (or later) and with an exception."""

    id: str
    or_later: bool = False
    exception: str | None = None


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


# ---------------------------------------------------------------- parser


@dataclass(frozen=True)
class _Token:
    kind: str  # WORD, LPAREN, RPAREN, END
    text: str
    pos: int


def _tokenize(expr: str) -> list[_Token]:
    tokens: list[_Token] = []
    i, n = 0, len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
        elif c in "()":
            tokens.append(_Token("LPAREN" if c == "(" else "RPAREN", c, i))
            i += 1
        else:
            j = i
            while j < n and not expr[j].isspace() and expr[j] not in "()":
                j += 1
            tokens.append(_Token("WORD", expr[i:j], i))
            i = j
    tokens.append(_Token("END", "", n))
    return tokens


def _is_kw(tok: _Token, kw: str) -> bool:
    return tok.kind == "WORD" and tok.text.upper() == kw


class _Parser:
    def __init__(self, expr: str) -> None:
        self._tokens = _tokenize(expr)
        self._pos = 0

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        if tok.kind != "END":
            self._pos += 1
        return tok

    def parse(self) -> Node:
        if self._peek().kind == "END":
            raise SpdxSyntaxError("empty license expression")
        node = self._or()
        tok = self._peek()
        if tok.kind == "END":
            return node
        if tok.kind == "RPAREN":
            raise SpdxSyntaxError(f"unbalanced ')' at position {tok.pos}")
        if _is_kw(tok, "WITH"):
            raise SpdxSyntaxError(
                f"WITH must directly follow a license id (position {tok.pos})"
            )
        raise UnknownOperatorError(
            f"unknown operator or missing AND/OR before {tok.text!r} "
            f"at position {tok.pos}"
        )

    def _or(self) -> Node:
        node = self._and()
        while _is_kw(self._peek(), "OR"):
            self._advance()
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while _is_kw(self._peek(), "AND"):
            self._advance()
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        node = self._atom()
        if _is_kw(self._peek(), "WITH"):
            self._advance()
            tok = self._advance()
            if tok.kind != "WORD" or not _EXCEPTION_RE.fullmatch(tok.text):
                raise SpdxSyntaxError(
                    f"expected exception id after WITH (position {tok.pos})"
                )
            if not isinstance(node, License) or node.exception is not None:
                raise SpdxSyntaxError(
                    f"WITH must follow a simple license id (position {tok.pos})"
                )
            node = License(node.id, node.or_later, tok.text)
        return node

    def _atom(self) -> Node:
        tok = self._advance()
        if tok.kind == "LPAREN":
            node = self._or()
            close = self._peek()
            if close.kind == "RPAREN":
                self._advance()
                return node
            if close.kind == "END":
                raise SpdxSyntaxError("missing ')' before end of expression")
            if close.kind == "WORD" and not _is_kw(close, "WITH"):
                raise UnknownOperatorError(
                    f"unknown operator or missing AND/OR before {close.text!r} "
                    f"at position {close.pos}"
                )
            raise SpdxSyntaxError(f"expected ')' at position {close.pos}")
        if tok.kind == "RPAREN":
            raise SpdxSyntaxError(f"unexpected ')' at position {tok.pos}")
        if tok.kind == "END":
            raise SpdxSyntaxError("unexpected end of expression; expected a license id")
        if tok.text.upper() in _KEYWORDS:
            raise SpdxSyntaxError(
                f"operator {tok.text!r} at position {tok.pos} has no license id before it"
            )
        match = _LICENSE_RE.fullmatch(tok.text)
        if match is None:
            raise SpdxSyntaxError(
                f"invalid license id {tok.text!r} at position {tok.pos}"
            )
        return License(match.group(1), or_later=match.group(2) == "+")


def parse_expression(expr: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for an unrecognised operator word.
    """
    if not isinstance(expr, str):
        raise SpdxSyntaxError(
            f"license expression must be a string, not {type(expr).__name__}"
        )
    return _Parser(expr).parse()


# ---------------------------------------------------------------- policy


def _norm(value: str) -> str:
    return " ".join(value.split()).upper()


def _norm_set(name: str, values: Iterable[str]) -> frozenset[str]:
    if isinstance(values, str):
        raise TypeError(f"{name} must be a collection of strings, not a string")
    out = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} entries must be strings, not {type(value).__name__}")
        if value.strip():
            out.add(_norm(value))
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm_set("allowed", self.allowed))
        object.__setattr__(self, "denied", _norm_set("denied", self.denied))
        object.__setattr__(self, "review", _norm_set("review", self.review))

    def lookup(self, key: str) -> str | None:
        """Decision of the lists naming ``key``, or ``None`` if none names it.

        Precedence when several lists name it: denied, then review, then allowed.
        """
        key = _norm(key)
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class LicenseDecision:
    """Decision for one simple license (optionally with its exception)."""

    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class ExpressionResult:
    expression: str
    decision: str
    leaves: tuple[LicenseDecision, ...] = field(default=())


def _leaf_key(node: License) -> str:
    return f"{node.id}{'+' if node.or_later else ''}"


def _decide_leaf(node: License, policy: LicensePolicy) -> LicenseDecision:
    base = _leaf_key(node)
    if node.exception is not None:
        whole = f"{base} WITH {node.exception}"
        decision = policy.lookup(whole)
        if decision is not None:
            return LicenseDecision(whole, decision, f"{whole} is listed as {decision}")
    decision = policy.lookup(base)
    if decision is not None:
        return LicenseDecision(base, decision, f"{base} is listed as {decision}")
    return LicenseDecision(base, DENY, f"{base} is not on any policy list")


def _combine(node: Node, policy: LicensePolicy, leaves: list[LicenseDecision]) -> str:
    if isinstance(node, License):
        leaf = _decide_leaf(node, policy)
        leaves.append(leaf)
        return leaf.decision
    left = _combine(node.left, policy, leaves)
    right = _combine(node.right, policy, leaves)
    if isinstance(node, Or):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(expr: str, policy: LicensePolicy) -> ExpressionResult:
    """Evaluate one SPDX expression against ``policy``.

    Raises the parser errors for malformed expressions.
    """
    node = parse_expression(expr)
    leaves: list[LicenseDecision] = []
    decision = _combine(node, policy, leaves)
    return ExpressionResult(expr, decision, tuple(leaves))


# ---------------------------------------------------------------- inventory


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reason: str
    leaves: tuple[LicenseDecision, ...] = field(default=())


@dataclass(frozen=True)
class PolicyReport:
    components: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == REVIEW)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if self.denied:
            return "fail"
        if self.review:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _judge_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            "<unknown>", None, None, DENY,
            f"malformed component: expected a mapping, got {type(component).__name__}",
        )
    name = component.get("name")
    name_s = name if isinstance(name, str) and name else "<unnamed>"
    version = component.get("version")
    version_s = version if isinstance(version, str) else None

    raw = component.get("license", component.get("license_expression"))
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(name_s, version_s, raw, DENY, "missing license")
    if not isinstance(raw, str):
        return ComponentDecision(
            name_s, version_s, raw, DENY,
            f"malformed license: expected a string, got {type(raw).__name__}",
        )
    try:
        result = evaluate_expression(raw, policy)
    except SpdxError as exc:
        return ComponentDecision(
            name_s, version_s, raw, DENY, f"malformed license {raw!r}: {exc}"
        )
    reasons = "; ".join(leaf.reason for leaf in result.leaves)
    return ComponentDecision(
        name_s, version_s, raw, result.decision, reasons, result.leaves
    )


def evaluate_inventory(
    components: Sequence[Mapping[str, Any]], policy: LicensePolicy
) -> PolicyReport:
    """Judge every component of an inventory against ``policy``.

    Each component is a mapping with ``name``, optional ``version`` and a
    ``license`` (or ``license_expression``) SPDX string.  Components are
    reported in input order; a bad component never stops the others.
    """
    return PolicyReport(tuple(_judge_component(c, policy) for c in components))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression into a small AST
using a recursive-descent parser.  Grammar (``AND`` binds tighter than ``OR``,
``WITH`` attaches an exception to a single license id)::

    expr     := and_expr ( "OR" and_expr )*
    and_expr := with_expr ( "AND" with_expr )*
    with_expr:= atom ( "WITH" exception_id )?
    atom     := license_id ["+"] | "(" expr ")"

Malformed input raises :class:`SpdxSyntaxError`; an operator in operator
position that is not ``AND``, ``OR`` or ``WITH`` raises the dedicated
:class:`SpdxUnknownOperatorError`.  Operators are upper case only, as in SPDX.

:class:`LicensePolicy` holds three lists of license ids: ``allowed``,
``denied`` and ``review`` (copyleft review).  Ids match case-insensitively.
Each license leaf is decided on its own, in this order: a leaf on the denied
list is denied; otherwise a leaf on the review list needs review; otherwise a
leaf on the allowed list is allowed; a leaf on no list is denied.  A
``WITH`` leaf is looked up as a whole (``"GPL-2.0-only WITH
Classpath-exception-2.0"``) first; only when no list names the whole does the
license id alone decide.  Compound verdicts combine the leaf verdicts: ``OR``
takes the best (lowest) verdict and ``AND`` the worst (highest), with the
ordering ``allow < review < deny``.

:func:`evaluate_inventory` judges each component of an inventory.  A
component whose license is missing, not a string, empty or malformed is
denied with a reason, and the remaining components are still judged.  The
gate passes only when every component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxSyntaxError",
    "SpdxUnknownOperatorError",
    "LicenseId",
    "WithException",
    "AndNode",
    "OrNode",
    "Node",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_MAX_DEPTH = 64

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<lparen>\() |
        (?P<rparen>\)) |
        (?P<word>[A-Za-z0-9.\-:_]+\+?)
    )
    """,
    re.VERBOSE,
)
_OPERATORS = frozenset({"AND", "OR", "WITH"})


class SpdxSyntaxError(ValueError):
    """Raised for any malformed SPDX license expression (fail-closed)."""


class SpdxUnknownOperatorError(SpdxSyntaxError):
    """Raised when an operator-position token is not AND, OR or WITH."""


@dataclass(frozen=True)
class LicenseId:
    """A single license id, optionally with the ``+`` ("or later") suffix."""

    identifier: str

    @property
    def or_later(self) -> bool:
        return self.identifier.endswith("+")


@dataclass(frozen=True)
class WithException:
    """A license id qualified by an exception: ``<license> WITH <exception>``."""

    license: LicenseId
    exception: str


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseId, WithException, AndNode, OrNode]


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "word"
    text: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    text = expression
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        kind = match.lastgroup or ""
        tokens.append(_Token(kind, match.group(kind)))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expr(0)
        if self._pos != len(self._tokens):
            self._fail_operator_position()
        return node

    # -- helpers -----------------------------------------------------------
    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail_operator_position(self) -> None:
        token = self._peek()
        assert token is not None
        if token.kind == "word" and token.text not in _OPERATORS:
            if token.text.upper() in _OPERATORS:
                raise SpdxSyntaxError(
                    f"operator {token.text!r} must be upper case"
                )
            raise SpdxUnknownOperatorError(
                f"unknown operator {token.text!r} in {self._source!r}"
            )
        raise SpdxSyntaxError(
            f"unexpected token {token.text!r} in {self._source!r}"
        )

    def _check_depth(self, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise SpdxSyntaxError(
                f"license expression nested deeper than {_MAX_DEPTH} levels"
            )

    # -- grammar -----------------------------------------------------------
    def _expr(self, depth: int) -> Node:
        self._check_depth(depth)
        node = self._and_expr(depth)
        while self._peek() is not None and self._peek().text == "OR" and (
            self._peek().kind == "word"
        ):
            self._advance()
            node = OrNode(node, self._and_expr(depth))
        return node

    def _and_expr(self, depth: int) -> Node:
        node = self._with_expr(depth)
        while (
            self._peek() is not None
            and self._peek().kind == "word"
            and self._peek().text == "AND"
        ):
            self._advance()
            node = AndNode(node, self._with_expr(depth))
        return node

    def _with_expr(self, depth: int) -> Node:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(
                f"expected a license but the expression ended: {self._source!r}"
            )
        if token.kind == "lparen":
            self._advance()
            inner = self._expr(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != "rparen":
                raise SpdxSyntaxError(f"missing ')' in {self._source!r}")
            self._advance()
            return inner
        if token.kind == "rparen":
            raise SpdxSyntaxError(f"unexpected ')' in {self._source!r}")
        if token.text in _OPERATORS:
            raise SpdxSyntaxError(
                f"expected a license id, found operator {token.text!r} "
                f"in {self._source!r}"
            )
        license_id = LicenseId(self._advance().text)
        following = self._peek()
        if following is not None and following.kind == "word" and following.text == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "word" or exc.text in _OPERATORS:
                raise SpdxSyntaxError(
                    f"WITH must be followed by an exception id in {self._source!r}"
                )
            if exc.text.endswith("+"):
                raise SpdxSyntaxError(
                    f"exception id may not carry '+' in {self._source!r}"
                )
            self._advance()
            return WithException(license_id, exc.text)
        return license_id


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` (or its subclass
    :class:`SpdxUnknownOperatorError`) for anything malformed.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError("license expression must be a string")
    tokens = _tokenize(expression)
    return _Parser(tokens, expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review license ids (case-insensitive)."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise(self.allowed))
        object.__setattr__(self, "denied", _normalise(self.denied))
        object.__setattr__(self, "review", _normalise(self.review))

    def decide_key(self, key: str) -> tuple[str, str] | None:
        """Return ``(verdict, list_name)`` for a literal key, or ``None``."""
        norm = _key(key)
        if norm in self.denied:
            return DENY, "denied"
        if norm in self.review:
            return REVIEW, "review"
        if norm in self.allowed:
            return ALLOW, "allowed"
        return None


def _key(text: str) -> str:
    return " ".join(text.split()).upper()


def _normalise(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(_key(i) for i in ids)


def _leaf_verdict(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Decide one leaf (a license id or a ``WITH`` pair) on its own."""
    if isinstance(node, WithException):
        whole = f"{node.license.identifier} WITH {node.exception}"
        hit = policy.decide_key(whole)
        if hit is not None:
            verdict, list_name = hit
            return verdict, f"{whole} is on the {list_name} list"
        license_text = node.license.identifier
    else:
        license_text = node.identifier
    hit = policy.decide_key(license_text)
    if hit is not None:
        verdict, list_name = hit
        return verdict, f"{license_text} is on the {list_name} list"
    return DENY, f"{license_text} is on no policy list"


def _combine(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, (LicenseId, WithException)):
        return _leaf_verdict(node, policy)
    left_v, left_r = _combine(node.left, policy)
    right_v, right_r = _combine(node.right, policy)
    if isinstance(node, OrNode):
        return (left_v, left_r) if _RANK[left_v] <= _RANK[right_v] else (right_v, right_r)
    return (left_v, left_r) if _RANK[left_v] >= _RANK[right_v] else (right_v, right_r)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(verdict, reason)`` for an expression.

    ``verdict`` is ``"allow"``, ``"review"`` or ``"deny"``.  Malformed input
    raises :class:`SpdxSyntaxError`.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _combine(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _decide_component(record: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(record, Mapping):
        raise TypeError("each component must be a mapping")
    name = record.get("name")
    version = record.get("version")
    name_s = name if isinstance(name, str) else ""
    version_s = version if isinstance(version, str) else ""
    raw = record.get("license")

    def deny(license_text: str, reason: str) -> ComponentDecision:
        return ComponentDecision(name_s, version_s, license_text, DENY, reason)

    if raw is None:
        return deny("", "no license declared")
    if not isinstance(raw, str):
        return deny("", "license is not a string")
    if not raw.strip():
        return deny("", "license is empty")
    try:
        verdict, reason = evaluate_expression(raw, policy)
    except SpdxSyntaxError as exc:
        return deny(raw, f"malformed license expression: {exc}")
    return ComponentDecision(name_s, version_s, raw, verdict, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Judge every component; a bad record is denied, the others still judged.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license``.  A non-mapping component is denied, not raised.
    """
    decisions: list[ComponentDecision] = []
    for index, record in enumerate(components):
        try:
            decisions.append(_decide_component(record, policy))
        except TypeError as exc:
            decisions.append(
                ComponentDecision(f"#{index}", "", "", DENY, str(exc))
            )
    return GateReport(tuple(decisions))

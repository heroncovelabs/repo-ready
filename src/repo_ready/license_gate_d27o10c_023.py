"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  Three pieces:

- :func:`parse_expression` is a recursive-descent parser for SPDX license
  expressions with ``AND``, ``OR``, ``WITH`` and parentheses.  ``AND`` binds
  tighter than ``OR``.  ``WITH`` attaches an exception to a single license id.
  Malformed input and unknown operators raise :class:`LicenseExpressionError`
  (or its subclass :class:`UnknownOperatorError`); nothing is guessed.
- :class:`LicensePolicy` holds an allowlist, a denylist and a copyleft
  review list.  Each license is decided on its own: the denylist wins, then
  the review list, then the allowlist; a license on no list is denied.
  A ``WITH`` term is looked up as a whole (``"GPL-2.0-only WITH
  Classpath-exception-2.0"``) first; if no list names the whole, the license
  id alone decides.
- :func:`evaluate_inventory` judges every component of an inventory.  Its
  expression is combined with ``OR`` taking the best verdict of its parts and
  ``AND`` the worst.  A component with a missing or malformed license is
  denied with a reason and the remaining components are still judged.

Verdicts are ordered ``allow`` < ``review`` < ``deny``.  Identifiers match
case-insensitively and surrounding whitespace is ignored.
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
    "LicenseExpressionError",
    "UnknownOperatorError",
    "LicenseRef",
    "Binary",
    "parse_expression",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = {"AND", "OR", "WITH"}
_LICENSE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-:_]*\+?$")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when an operator other than AND, OR or WITH appears."""


# ---------------------------------------------------------------- AST / parser


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    @property
    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Binary:
    """``AND`` or ``OR`` of two sub-expressions."""

    op: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = Union[LicenseRef, Binary]


def _tokenize(text: str) -> list[str]:
    spaced = text.replace("(", " ( ").replace(")", " ) ")
    return spaced.split()


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionError(
                f"unexpected end of expression {self._text!r}"
            )
        self._pos += 1
        return tok

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        tok = self._peek()
        if tok is not None:
            if tok == ")":
                raise LicenseExpressionError(
                    f"unbalanced ')' in {self._text!r}"
                )
            self._unexpected_operator(tok)
        return node

    def _unexpected_operator(self, tok: str) -> None:
        if tok == "(" or _keyword(tok) is not None or tok == ")":
            raise LicenseExpressionError(
                f"unexpected token {tok!r} in {self._text!r}"
            )
        raise UnknownOperatorError(
            f"unknown operator {tok!r} in {self._text!r}"
        )

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while _keyword(self._peek()) == "OR":
            self._next()
            node = Binary("OR", node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while _keyword(self._peek()) == "AND":
            self._next()
            node = Binary("AND", node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        node = self._parse_atom()
        if _keyword(self._peek()) == "WITH":
            self._next()
            if not isinstance(node, LicenseRef):
                raise LicenseExpressionError(
                    f"WITH must follow a license id in {self._text!r}"
                )
            exc = self._next()
            if exc == "(" or exc == ")" or _keyword(exc) is not None:
                raise LicenseExpressionError(
                    f"WITH needs an exception id, found {exc!r} in {self._text!r}"
                )
            _check_id(exc, self._text)
            node = LicenseRef(node.license_id, exc)
        return node

    def _parse_atom(self) -> Node:
        tok = self._next()
        if tok == "(":
            node = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError(
                    f"missing ')' in {self._text!r}"
                )
            self._next()
            return node
        if tok == ")":
            raise LicenseExpressionError(f"unexpected ')' in {self._text!r}")
        if _keyword(tok) is not None:
            raise LicenseExpressionError(
                f"operator {tok!r} without a license id in {self._text!r}"
            )
        _check_id(tok, self._text)
        return LicenseRef(tok)


def _keyword(tok: str | None) -> str | None:
    if tok is None:
        return None
    upper = tok.upper()
    return upper if upper in _OPERATORS else None


def _check_id(tok: str, text: str) -> None:
    if not _LICENSE_ID.match(tok):
        raise LicenseExpressionError(
            f"malformed license id {tok!r} in {text!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any malformed input and
    :class:`UnknownOperatorError` for an operator other than AND, OR or WITH.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


# ---------------------------------------------------------------- policy


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries may be whole ``WITH`` terms, e.g.
    ``"GPL-2.0-only WITH Classpath-exception-2.0"``.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in denied))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in review))

    def lookup(self, key: str) -> tuple[str, str] | None:
        """Return ``(verdict, list_name)`` if ``key`` is on a list, else None.

        The denylist wins over the review list, which wins over the allowlist.
        """
        k = _norm(key)
        if k in self.denied:
            return DENY, "denied list"
        if k in self.review:
            return REVIEW, "copyleft review list"
        if k in self.allowed:
            return ALLOW, "allowed list"
        return None

    def decide_leaf(self, ref: LicenseRef) -> "LeafDecision":
        if ref.exception is not None:
            hit = self.lookup(ref.text)
            if hit is not None:
                verdict, where = hit
                return LeafDecision(ref.text, verdict, f"{where} (whole WITH term)")
        hit = self.lookup(ref.license_id)
        if hit is None:
            return LeafDecision(ref.text, DENY, "not on any policy list")
        verdict, where = hit
        return LeafDecision(ref.text, verdict, where)


# ---------------------------------------------------------------- decisions


@dataclass(frozen=True)
class LeafDecision:
    license: str
    verdict: str
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    verdict: str
    reason: str
    leaves: tuple[LeafDecision, ...] = ()


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: Any
    verdict: str
    reason: str
    leaves: tuple[LeafDecision, ...] = ()


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only if every component is allowed (fail-closed)."""
        return all(d.verdict == ALLOW for d in self.decisions)

    def with_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == verdict)


def _combine(op: str, left: str, right: str) -> str:
    # OR takes the best (lowest rank); AND takes the worst (highest rank).
    if op == "OR":
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def _evaluate_node(
    node: Node, policy: LicensePolicy, leaves: list[LeafDecision]
) -> str:
    if isinstance(node, LicenseRef):
        leaf = policy.decide_leaf(node)
        leaves.append(leaf)
        return leaf.verdict
    left = _evaluate_node(node.left, policy, leaves)
    right = _evaluate_node(node.right, policy, leaves)
    return _combine(node.op, left, right)


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Judge one SPDX expression.  Raises :class:`LicenseExpressionError`."""
    node = parse_expression(text)
    leaves: list[LeafDecision] = []
    verdict = _evaluate_node(node, policy, leaves)
    reason = "; ".join(f"{d.license}: {d.verdict} ({d.reason})" for d in leaves)
    return ExpressionDecision(text, verdict, reason, tuple(leaves))


def _component_decision(
    component: Any, policy: LicensePolicy
) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            "<invalid>", "", component, DENY, "component is not a mapping"
        )
    name = str(component.get("name") or "")
    version = str(component.get("version") or "")
    lic = component.get("license")
    if not isinstance(lic, str) or not lic.strip():
        return ComponentDecision(
            name, version, lic, DENY, "license is missing or empty"
        )
    try:
        result = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, lic, DENY, f"malformed license: {exc}")
    return ComponentDecision(
        name, version, lic, result.verdict, result.reason, result.leaves
    )


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateReport:
    """Judge every component; malformed components are denied, not raised."""
    return GateReport(
        tuple(_component_decision(c, policy) for c in components)
    )

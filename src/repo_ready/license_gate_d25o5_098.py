"""Evaluate SPDX license expressions and gate a dependency inventory on license policy.

Pure standard library.  Two public entry points:

- :func:`parse_expression` / :func:`evaluate_expression` work on SPDX license
  expressions.  Grammar (``AND`` binds tighter than ``OR``; ``WITH`` binds to a
  single license id)::

      expr    := and_expr ( "OR" and_expr )*
      and_expr := with_expr ( "AND" with_expr )*
      with_expr := license_id ( "WITH" exception_id )? | "(" expr ")"

  Operators are case-sensitive upper-case keywords, as SPDX requires.  Anything
  that does not fit the grammar, including unknown operators, raises
  :class:`SpdxSyntaxError` (fail-closed).

- :func:`evaluate_policy` takes a component inventory (a list of mappings with a
  non-empty string ``name`` and a non-empty string ``license`` expression) and
  three policy sets: ``allowlist``, ``denylist`` and ``copyleft_review``.  Each
  component gets one :class:`ComponentDecision`:

  - ``deny``: the expression cannot be satisfied using allowed licenses only
    because a denied license is required, or the expression is malformed.
  - ``review``: the expression is satisfiable only with copyleft-review licenses.
  - ``allow``: every alternative that satisfies the expression is allowed.

Licenses are compared case-insensitively.  A license appearing in
``denylist`` is never acceptable; a license not in ``allowlist`` is not
acceptable either (fail-closed), unless it is in ``copyleft_review``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "SpdxSyntaxError",
    "evaluate_expression",
    "evaluate_policy",
    "license_ids",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*(?::[A-Za-z0-9.\-+]+)?$")
_KEYWORDS = frozenset({"AND", "OR", "WITH"})


class SpdxSyntaxError(ValueError):
    """Raised for any malformed SPDX expression, unknown operator included."""


@dataclass(frozen=True)
class _License:
    """A license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class _Node:
    """Expression tree node: ``op`` is ``"LICENSE"``, ``"AND"`` or ``"OR"``."""

    op: str
    children: tuple[Any, ...] = ()
    license: _License | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``decision`` is :data:`ALLOW`, :data:`DENY` or :data:`REVIEW`; ``reason``
    is a short human-readable explanation.
    """

    name: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    return tokens


def parse_expression(text: object) -> _Node:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-empty string or does not
            match the grammar (unbalanced parentheses, dangling or unknown
            operators, a missing exception after ``WITH`` and so on).
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    parser = _Parser(tokens, text)
    node = parser.parse_expr()
    if parser.pos != len(tokens):
        raise SpdxSyntaxError(f"unexpected token {tokens[parser.pos]!r} in {text!r}")
    return node


class _Parser:
    """Recursive-descent parser over the token list produced by :func:`_tokenize`."""

    def __init__(self, tokens: list[str], source: str) -> None:
        self.tokens = tokens
        self.source = source
        self.pos = 0

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self.source!r}")
        self.pos += 1
        return token

    def parse_expr(self) -> _Node:
        children = [self.parse_and()]
        while self._peek() == "OR":
            self.pos += 1
            children.append(self.parse_and())
        return children[0] if len(children) == 1 else _Node("OR", tuple(children))

    def parse_and(self) -> _Node:
        children = [self.parse_with()]
        while self._peek() == "AND":
            self.pos += 1
            children.append(self.parse_with())
        return children[0] if len(children) == 1 else _Node("AND", tuple(children))

    def parse_with(self) -> _Node:
        node = self.parse_primary()
        if self._peek() == "WITH":
            # A parenthesized group ends in ")"; SPDX allows WITH only after a bare license id.
            if node.op != "LICENSE" or self.tokens[self.pos - 1] == ")":
                raise SpdxSyntaxError(f"WITH must follow a license id in {self.source!r}")
            self.pos += 1
            exception = self._advance()
            if exception == "(" or exception == ")" or exception in _KEYWORDS:
                raise SpdxSyntaxError(f"invalid exception {exception!r} in {self.source!r}")
            if not _LICENSE_ID_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception id {exception!r}")
            lic = node.license
            node = _Node("LICENSE", (), _License(lic.license_id, exception))
        return node

    def parse_primary(self) -> _Node:
        token = self._advance()
        if token == "(":
            node = self.parse_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self.source!r}")
            self.pos += 1
            return node
        if token == ")" or token in _KEYWORDS:
            raise SpdxSyntaxError(f"unexpected {token!r} in {self.source!r}")
        if not _LICENSE_ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        return _Node("LICENSE", (), _License(token))


def license_ids(node: _Node) -> list[str]:
    """Return every license id in ``node`` in source order (exceptions excluded)."""
    if node.op == "LICENSE":
        return [node.license.license_id]
    out: list[str] = []
    for child in node.children:
        out.extend(license_ids(child))
    return out


def _normalise(values: Iterable[object], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a collection of license ids")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {value!r}")
        result.add(value.strip().lower())
    return frozenset(result)


def _satisfiable(node: _Node, usable: frozenset[str]) -> bool:
    """True when ``node`` can be satisfied using only licenses in ``usable``."""
    if node.op == "LICENSE":
        return node.license.license_id.lower() in usable
    if node.op == "AND":
        return all(_satisfiable(child, usable) for child in node.children)
    return any(_satisfiable(child, usable) for child in node.children)


def evaluate_expression(text: object, allowed: Iterable[object]) -> bool:
    """Return True when the expression can be satisfied with only ``allowed`` licenses.

    ``AND`` requires every operand, ``OR`` requires one, and a ``WITH``
    exception does not change the license id that is checked.

    Raises:
        SpdxSyntaxError: When the expression is malformed.
        TypeError: When ``allowed`` is a string or not iterable.
        ValueError: When an allowed entry is not a non-empty string.
    """
    node = parse_expression(text)
    return _satisfiable(node, _normalise(allowed, "allowed"))


def _component_fields(component: object, index: int) -> tuple[str, str]:
    field = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise ValueError(f"{field} must be a mapping")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field}.name must be a non-empty string")
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError(f"{field}.license must be a non-empty string")
    return name.strip(), expression.strip()


def _decide(name: str, expression: str, allow: frozenset[str], review: frozenset[str],
            deny: frozenset[str]) -> ComponentDecision:
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        # Fail-closed: an expression we cannot read is never allowed.
        return ComponentDecision(name, expression, DENY, f"malformed expression: {error}")
    ids = license_ids(node)
    denied = sorted({lic for lic in ids if lic.lower() in deny})
    if _satisfiable(node, allow):
        return ComponentDecision(name, expression, ALLOW, "satisfied by allowlisted licenses")
    if _satisfiable(node, allow | review):
        return ComponentDecision(
            name, expression, REVIEW, "requires copyleft review: needs a copyleft-review license"
        )
    if denied:
        reason = f"denylisted license(s): {', '.join(denied)}"
    else:
        reason = "no satisfying combination of allowlisted licenses"
    return ComponentDecision(name, expression, DENY, reason)


def evaluate_policy(
    components: object,
    allowlist: Iterable[object],
    denylist: Iterable[object],
    copyleft_review: Iterable[object],
) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Policy precedence for an expression:

    1. ``allow`` when it can be satisfied with allowlisted licenses only.
       A denylisted license is never counted as allowlisted, even if listed.
    2. ``review`` when it can be satisfied only by adding copyleft-review
       licenses (denylisted ones excluded).
    3. ``deny`` otherwise, or when the expression is malformed.

    Each component is a mapping with a non-empty string ``name`` and a
    non-empty string ``license`` expression.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a policy
            argument is a string or not iterable.
        ValueError: When a component is malformed or a policy entry is not a
            non-empty string.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allowed = _normalise(allowlist, "allowlist")
    denied = _normalise(denylist, "denylist")
    review = _normalise(copyleft_review, "copyleft_review")
    allow_set = allowed - denied
    review_set = review - denied - allow_set
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, expression = _component_fields(component, index)
        decisions.append(_decide(name, expression, allow_set, review_set, denied))
    return decisions

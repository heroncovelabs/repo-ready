"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parseSpdxExpression` turns an SPDX license
expression into a small tree using a recursive-descent parser that supports
``AND``, ``OR``, ``WITH`` and nested parentheses.  Operator precedence follows
SPDX: ``WITH`` binds tightest, then ``AND``, then ``OR``.  Any malformed
expression or unknown operator raises :class:`SpdxSyntaxError` (fail-closed).

:func:`evaluateComponentPolicy` takes a sequence of components (each a mapping
with a non-empty string ``name`` and a string ``license`` expression) and a
policy mapping with the optional sets ``allow``, ``deny`` and ``copyleft``
(license identifiers, compared case-sensitively after stripping whitespace).
Each component receives one :class:`ComponentDecision` whose ``status`` is
one of :data:`STATUSES`.

Decision rules for a component whose expression is valid:

- ``invalid``: the expression is malformed (reason carries the syntax error).
- ``denied``: the expression cannot be satisfied with allowed licenses, or
  the expression is satisfiable only through denied licenses.  Formally, the
  component is denied when no choice of licenses (honouring AND/OR) avoids
  the denylist.
- ``review``: the expression can be satisfied without denied licenses, but
  every such choice needs a copyleft license that requires review.
- ``allowed``: otherwise.

When an ``allow`` set is given, a license not in it counts as denied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "INVALID",
    "REVIEW",
    "STATUSES",
    "ComponentDecision",
    "SpdxSyntaxError",
    "evaluateComponentPolicy",
    "parseSpdxExpression",
    "spdxLicenseIds",
]

ALLOWED = "allowed"
REVIEW = "review"
DENIED = "denied"
INVALID = "invalid"
STATUSES: tuple[str, ...] = (ALLOWED, REVIEW, DENIED, INVALID)

_OPERATORS = ("AND", "OR", "WITH")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndExpr:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrExpr:
    left: "Node"
    right: "Node"


Node = Union[LicenseRef, AndExpr, OrExpr]


def spdxLicenseIds(node: Node) -> list[LicenseRef]:
    """Return every :class:`LicenseRef` leaf of ``node`` in source order."""
    if isinstance(node, LicenseRef):
        return [node]
    return spdxLicenseIds(node.left) + spdxLicenseIds(node.right)


# ---------------------------------------------------------------------------
# Tokeniser and recursive-descent parser
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    current = ""
    for char in text:
        if char in "()":
            if current:
                tokens.append(current)
                current = ""
            tokens.append(char)
        elif char.isspace():
            if current:
                tokens.append(current)
                current = ""
        else:
            current += char
    if current:
        tokens.append(current)
    return tokens


class _Parser:
    """Grammar (lowest to highest precedence)::

        expr    := and_expr ( "OR" and_expr )*
        and_expr := with_expr ( "AND" with_expr )*
        with_expr := atom ( "WITH" exception )?
        atom    := "(" expr ")" | license_id
    """

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression in {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._advance()
            node = OrExpr(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._advance()
            node = AndExpr(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._atom()
        if isinstance(token, LicenseRef) and self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if not _is_identifier(exception):
                raise SpdxSyntaxError(f"invalid exception {exception!r} in {self._text!r}")
            return LicenseRef(token.license_id, exception)
        return token

    def _atom(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expr()
            closing = self._peek()
            if closing != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._advance()
            return node
        if token == ")":
            raise SpdxSyntaxError(f"unexpected ')' in {self._text!r}")
        if token in _OPERATORS:
            raise SpdxSyntaxError(f"operator {token!r} without a license in {self._text!r}")
        if not _is_identifier(token):
            raise SpdxSyntaxError(f"invalid license identifier {token!r} in {self._text!r}")
        return LicenseRef(token)


def _is_identifier(token: str) -> bool:
    """Accept SPDX idstrings: letters, digits, ``.``, ``-`` and ``+``."""
    if not token or token in _OPERATORS or token in ("(", ")"):
        return False
    return all(char.isalnum() or char in ".-+" for char in token)


def parseSpdxExpression(text: object) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: When ``text`` is not a string, is empty or blank,
            has unbalanced parentheses, has a misplaced or unknown operator,
            or contains an invalid identifier.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    # Operators are case-sensitive in SPDX; lowercase "and"/"or" are treated
    # as identifiers and therefore rejected by the parser when misplaced.
    return _Parser(tokens, text).parse()


# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``licenses`` lists the license ids named by the expression (source order),
    ``reason`` is a short human-readable explanation.
    """

    name: str
    expression: str
    status: str
    licenses: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalise_set(value: object, name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if not isinstance(value, (set, frozenset, list, tuple)):
        raise TypeError(f"policy {name!r} must be a set, list or tuple")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"policy {name!r} entries must be non-empty strings")
        result.add(item.strip())
    return frozenset(result)


def _satisfiable(node: Node, usable: Callable[[LicenseRef], bool]) -> bool:
    """True when some choice of licenses honouring AND/OR uses only usable leaves."""
    if isinstance(node, LicenseRef):
        return usable(node)
    if isinstance(node, AndExpr):
        return _satisfiable(node.left, usable) and _satisfiable(node.right, usable)
    return _satisfiable(node.left, usable) or _satisfiable(node.right, usable)


def _classify(node: Node, allow: frozenset[str] | None, deny: frozenset[str], copyleft: frozenset[str]) -> str:
    """Return the status of a valid expression under the policy sets."""

    def not_denied(leaf: LicenseRef) -> bool:
        if leaf.license_id in deny:
            return False
        return allow is None or leaf.license_id in allow

    def not_denied_or_review(leaf: LicenseRef) -> bool:
        return not_denied(leaf) and leaf.license_id not in copyleft

    if not _satisfiable(node, not_denied):
        return DENIED
    if not _satisfiable(node, not_denied_or_review):
        return REVIEW
    return ALLOWED


def evaluateComponentPolicy(
    components: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]
) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    ``components`` is a list or tuple of mappings with a non-empty string
    ``name`` and a string ``license`` expression.  ``policy`` is a mapping
    that may contain the sets ``allow`` (when present, licenses outside it are
    denied), ``deny`` and ``copyleft`` (licenses that need review).  Malformed
    components yield an ``invalid`` decision instead of raising.

    Raises:
        TypeError: When ``components`` is not a list or tuple, ``policy`` is
            not a mapping, or a policy set has the wrong type.
        ValueError: When a policy set contains blank or non-string entries.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, Mapping):
        raise TypeError(f"policy must be a mapping, got {type(policy).__name__}")
    allow_value = policy.get("allow")
    allow = None if allow_value is None else _normalise_set(allow_value, "allow")
    deny = _normalise_set(policy.get("deny"), "deny")
    copyleft = _normalise_set(policy.get("copyleft"), "copyleft")

    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(f"components[{index}]", "", INVALID, (), "component must be a mapping")
            )
            continue
        name = component.get("name")
        expression = component.get("license")
        label = name.strip() if isinstance(name, str) and name.strip() else f"components[{index}]"
        if not isinstance(name, str) or not name.strip():
            decisions.append(
                ComponentDecision(label, str(expression), INVALID, (), "name must be a non-empty string")
            )
            continue
        try:
            node = parseSpdxExpression(expression)
        except SpdxSyntaxError as error:
            decisions.append(ComponentDecision(label, str(expression), INVALID, (), str(error)))
            continue
        leaves = spdxLicenseIds(node)
        ids = tuple(leaf.license_id for leaf in leaves)
        status = _classify(node, allow, deny, copyleft)
        reason = _REASONS[status]
        decisions.append(ComponentDecision(label, expression.strip(), status, ids, reason))
    return decisions


_REASONS = {
    ALLOWED: "all licenses are permitted by policy",
    REVIEW: "satisfiable only through a copyleft license that needs review",
    DENIED: "no permitted license choice satisfies the expression",
    INVALID: "expression is malformed",
}

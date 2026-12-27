"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression
(``AND``, ``OR``, ``WITH`` and parentheses) into a tree using a recursive-descent
parser.  Malformed expressions raise :class:`SPDXSyntaxError` and unknown
operators raise :class:`SPDXUnknownOperatorError`; both derive from
:class:`SPDXExpressionError`.

Each single license id is decided first against a :class:`LicensePolicy`:

- ``deny`` if it is on the denied list, or on no list at all;
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowed list.

When several lists name it, the denied list wins, then review.  Ids are matched
case-insensitively.  ``LICENSE WITH EXCEPTION`` is first looked up as a whole;
if no list names the whole, the license alone decides.  Combination is
worst-of for ``AND`` and best-of for ``OR``.

:func:`evaluate_inventory` judges every component of an inventory.  A component
whose license is missing or malformed is denied with a reason, and the other
components are still judged.  The gate passes only if every component is
``allow``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SPDXExpressionError",
    "SPDXSyntaxError",
    "SPDXUnknownOperatorError",
    "LicenseId",
    "AndExpr",
    "OrExpr",
    "WithExpr",
    "Node",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class SPDXExpressionError(ValueError):
    """Base class for SPDX expression errors."""


class SPDXSyntaxError(SPDXExpressionError):
    """The expression is malformed."""


class SPDXUnknownOperatorError(SPDXExpressionError):
    """The expression uses an operator this evaluator does not support."""


# --------------------------------------------------------------------------- #
# AST
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LicenseId:
    id: str


@dataclass(frozen=True)
class WithExpr:
    license: str
    exception: str


@dataclass(frozen=True)
class AndExpr:
    children: tuple["Node", ...]


@dataclass(frozen=True)
class OrExpr:
    children: tuple["Node", ...]


Node = Union[LicenseId, WithExpr, AndExpr, OrExpr]


# --------------------------------------------------------------------------- #
# Tokenizer and parser
# --------------------------------------------------------------------------- #

_ID_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+:_"
)
_UNKNOWN_OP_WORDS = {"XOR", "XNOR", "NOT", "NAND", "NOR", "ANDNOT"}
_UNKNOWN_OP_SYMBOLS = {"&", "|", "/", "!"}

# Token kinds
_ID, _LPAREN, _RPAREN, _AND, _OR, _WITH, _END = "ID", "(", ")", "AND", "OR", "WITH", "END"


def _tokenize(expression: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(expression)
    while i < n:
        ch = expression[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append((_LPAREN, ch))
            i += 1
        elif ch == ")":
            tokens.append((_RPAREN, ch))
            i += 1
        elif ch in _UNKNOWN_OP_SYMBOLS:
            raise SPDXUnknownOperatorError(
                f"unknown operator {ch!r} at position {i} in {expression!r}"
            )
        elif ch in _ID_CHARS:
            j = i
            while j < n and expression[j] in _ID_CHARS:
                j += 1
            word = expression[i:j]
            upper = word.upper()
            if upper == "AND":
                tokens.append((_AND, word))
            elif upper == "OR":
                tokens.append((_OR, word))
            elif upper == "WITH":
                tokens.append((_WITH, word))
            elif upper in _UNKNOWN_OP_WORDS:
                raise SPDXUnknownOperatorError(
                    f"unknown operator {word!r} at position {i} in {expression!r}"
                )
            else:
                tokens.append((_ID, word))
            i = j
        else:
            raise SPDXSyntaxError(
                f"unexpected character {ch!r} at position {i} in {expression!r}"
            )
    tokens.append((_END, ""))
    return tokens


class _Parser:
    """Grammar (lowest precedence first)::

        or_expr   := and_expr ( OR and_expr )*
        and_expr  := with_expr ( AND with_expr )*
        with_expr := primary ( WITH ID )?      -- primary must be a bare id
        primary   := ID | '(' or_expr ')'
    """

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._pos = 0

    def _peek(self) -> tuple[str, str]:
        return self._tokens[self._pos]

    def _advance(self) -> tuple[str, str]:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _error(self, what: str) -> SPDXSyntaxError:
        kind, text = self._peek()
        found = "end of expression" if kind == _END else repr(text)
        return SPDXSyntaxError(f"expected {what}, found {found} in {self._expression!r}")

    def parse(self) -> Node:
        if self._peek()[0] == _END:
            raise SPDXSyntaxError("empty license expression")
        node = self._or_expr()
        if self._peek()[0] != _END:
            raise self._error("end of expression")
        return node

    def _or_expr(self) -> Node:
        children = [self._and_expr()]
        while self._peek()[0] == _OR:
            self._advance()
            children.append(self._and_expr())
        return children[0] if len(children) == 1 else OrExpr(tuple(children))

    def _and_expr(self) -> Node:
        children = [self._with_expr()]
        while self._peek()[0] == _AND:
            self._advance()
            children.append(self._with_expr())
        return children[0] if len(children) == 1 else AndExpr(tuple(children))

    def _with_expr(self) -> Node:
        if self._peek()[0] == _LPAREN:
            # A parenthesised group cannot take WITH: SPDX applies WITH to a
            # simple license id only.  A following WITH is then a syntax error.
            self._advance()
            node = self._or_expr()
            if self._peek()[0] != _RPAREN:
                raise self._error("')'")
            self._advance()
            return node
        if self._peek()[0] != _ID:
            raise self._error("a license id or '('")
        license_id = self._advance()[1]
        if self._peek()[0] == _WITH:
            self._advance()
            if self._peek()[0] != _ID:
                raise self._error("an exception id after WITH")
            return WithExpr(license_id, self._advance()[1])
        return LicenseId(license_id)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`SPDXUnknownOperatorError` for unsupported operators.
    """
    if not isinstance(expression, str):
        raise SPDXSyntaxError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


# --------------------------------------------------------------------------- #
# Policy and evaluation
# --------------------------------------------------------------------------- #


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review license ids (case-insensitive)."""

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            allowed=frozenset(_norm(x) for x in allowed),
            denied=frozenset(_norm(x) for x in denied),
            copyleft_review=frozenset(_norm(x) for x in copyleft_review),
        )

    def decide_name(self, name: str) -> tuple[str, str] | None:
        """Decide a single name (a license id or ``ID WITH EXC``).

        Returns ``(decision, list_name)`` or ``None`` if no list names it.
        The denied list wins over review, which wins over allowed.
        """
        key = _norm(name)
        if key in self.denied:
            return DENY, "denied"
        if key in self.copyleft_review:
            return REVIEW, "copyleft-review"
        if key in self.allowed:
            return ALLOW, "allowed"
        return None

    def decide_license(self, license_id: str) -> str:
        """Decide one license id on its own; unlisted ids are denied."""
        found = self.decide_name(license_id)
        return found[0] if found else DENY


def _worst(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


def _best(a: str, b: str) -> str:
    return a if _RANK[a] <= _RANK[b] else b


def _evaluate_node(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseId):
        return policy.decide_license(node.id)
    if isinstance(node, WithExpr):
        whole = policy.decide_name(f"{node.license} WITH {node.exception}")
        if whole is not None:
            return whole[0]
        return policy.decide_license(node.license)
    if isinstance(node, AndExpr):
        result = ALLOW
        for child in node.children:
            result = _worst(result, _evaluate_node(child, policy))
        return result
    if isinstance(node, OrExpr):
        result = DENY
        for child in node.children:
            result = _best(result, _evaluate_node(child, policy))
        return result
    raise TypeError(f"unknown AST node: {node!r}")


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return ``"allow"``, ``"review"`` or ``"deny"`` for an SPDX expression.

    Malformed expressions raise :class:`SPDXExpressionError`.
    """
    return _evaluate_node(parse_expression(expression), policy)


# --------------------------------------------------------------------------- #
# Inventory gate
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Component:
    name: str
    license: object
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: object
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _coerce(item: Component | Mapping[str, object]) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(
            name=str(item.get("name", "")),
            version=str(item.get("version", "") or ""),
            license=item.get("license"),
        )
    raise TypeError(f"unsupported component: {item!r}")


def _judge(component: Component, policy: LicensePolicy) -> ComponentDecision:
    def make(decision: str, reason: str) -> ComponentDecision:
        return ComponentDecision(component.name, component.version, component.license, decision, reason)

    lic = component.license
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return make(DENY, "license missing")
    if not isinstance(lic, str):
        return make(DENY, f"malformed license: expected a string, got {type(lic).__name__}")
    try:
        decision = evaluate_expression(lic, policy)
    except SPDXExpressionError as exc:
        return make(DENY, f"malformed license {lic!r}: {exc}")
    if decision == ALLOW:
        return make(ALLOW, f"allowed: {lic}")
    if decision == REVIEW:
        return make(REVIEW, f"copyleft review required: {lic}")
    return make(DENY, f"denied: {lic}")


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]],
    policy: LicensePolicy,
) -> GateResult:
    """Judge every component; the gate passes only if all are ``allow``."""
    return GateResult(tuple(_judge(_coerce(c), policy) for c in components))

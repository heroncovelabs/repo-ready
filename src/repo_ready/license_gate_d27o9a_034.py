"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an AST
using a recursive-descent parser.  Operator precedence is ``WITH`` (binds to a
single license id), then ``AND``, then ``OR`` (loosest).  Operators are
case-sensitive upper-case keywords as defined by SPDX.  Any malformed input
raises :class:`SpdxSyntaxError`; there is no silent fallback (fail-closed).

:func:`evaluate_gate` takes an inventory of components (each a mapping with a
non-empty string ``name`` and a non-empty string ``license`` expression) and a
policy mapping with three optional lists of license ids / expressions:

- ``allow``: license ids that are permitted.
- ``deny``: license ids that are forbidden.
- ``copyleft``: license ids that require human review.

Each component receives a :class:`ComponentDecision` with one of the verdicts
:data:`ALLOW`, :data:`DENY`, :data:`REVIEW`.  Each leaf license is judged in
this order: listed in ``deny`` -> deny; listed in ``allow`` -> allow; listed in
``copyleft`` -> review; anything else -> deny (allowlist policy, fail-closed).
``AND`` takes the worst operand verdict and ``OR`` the best, so
``MIT OR GPL-2.0-only`` is allowed when MIT is allowed.  A malformed license expression yields a ``deny``
decision carrying the syntax error message (fail-closed) rather than raising,
so that one bad component does not hide the rest of the inventory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "OrNode",
    "SpdxSyntaxError",
    "WithNode",
    "evaluate_gate",
    "expression_verdict",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

_OPERATORS = ("AND", "OR", "WITH")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class WithNode:
    """``license WITH exception``; the exception is an SPDX exception id."""

    license: LicenseNode
    exception: str


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more operands."""

    operands: tuple[Any, ...]


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more operands."""

    operands: tuple[Any, ...]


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
    """Recursive-descent parser: or_expr -> and_expr ('OR' and_expr)*."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._text = text

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression in {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Any:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        return node

    def _or_expr(self) -> Any:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> Any:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _primary(self) -> Any:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._advance()
            return node
        if token in (")",) or token in _OPERATORS:
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        license_node = LicenseNode(token)
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in ("(", ")") or exception in _OPERATORS:
                raise SpdxSyntaxError(f"expected exception id after WITH in {self._text!r}")
            return WithNode(license_node, exception)
        return license_node


def parse_expression(text: object) -> Any:
    """Parse an SPDX license expression into an AST.

    Returns a :class:`LicenseNode`, :class:`WithNode`, :class:`AndNode` or
    :class:`OrNode`.

    Raises:
        SpdxSyntaxError: For non-string, empty, or malformed input, including
            unbalanced parentheses, dangling operators, and operators in
            unexpected positions.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, text).parse()


# Verdict ranks: a higher rank is a better outcome.  AND takes the worst
# operand, OR takes the best one, so an OR with one allowed branch passes.
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}


def _normalise_policy(policy: object) -> dict[str, frozenset[str]]:
    if not isinstance(policy, Mapping):
        raise TypeError(f"policy must be a mapping, got {type(policy).__name__}")
    unknown = set(policy) - {"allow", "deny", "copyleft"}
    if unknown:
        raise ValueError(f"unknown policy key(s): {', '.join(sorted(map(str, unknown)))}")
    result: dict[str, frozenset[str]] = {}
    for key in ("allow", "deny", "copyleft"):
        values = policy.get(key, ())
        if not isinstance(values, (list, tuple, set, frozenset)):
            raise TypeError(f"policy {key!r} must be a list, got {type(values).__name__}")
        cleaned: set[str] = set()
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"policy {key!r} entries must be non-empty strings")
            cleaned.add(value.strip())
        result[key] = frozenset(cleaned)
    return result


def _leaf_verdict(key: str, license_id: str, policy: dict[str, frozenset[str]]) -> str:
    # Deny wins over every other list; an explicit allow wins over copyleft review.
    if key in policy["deny"] or license_id in policy["deny"]:
        return DENY
    if key in policy["allow"] or license_id in policy["allow"]:
        return ALLOW
    if key in policy["copyleft"] or license_id in policy["copyleft"]:
        return REVIEW
    # Allowlist policy: anything not explicitly allowed fails closed.
    return DENY


def _node_verdict(node: Any, policy: dict[str, frozenset[str]]) -> str:
    if isinstance(node, LicenseNode):
        return _leaf_verdict(node.license_id, node.license_id, policy)
    if isinstance(node, WithNode):
        key = f"{node.license.license_id} WITH {node.exception}"
        return _leaf_verdict(key, node.license.license_id, policy)
    verdicts = [_node_verdict(operand, policy) for operand in node.operands]
    if isinstance(node, AndNode):
        return min(verdicts, key=_RANK.__getitem__)
    return max(verdicts, key=_RANK.__getitem__)


def expression_verdict(expression: object, policy: object) -> str:
    """Return :data:`ALLOW`, :data:`REVIEW` or :data:`DENY` for an expression.

    Raises:
        SpdxSyntaxError: When the expression is malformed.
        TypeError, ValueError: When the policy is malformed.
    """
    normalised = _normalise_policy(policy)
    return _node_verdict(parse_expression(expression), normalised)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component; ``reason`` explains the verdict."""

    name: str
    license: str
    verdict: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _component_fields(component: object, index: int) -> tuple[str, str]:
    field = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise ValueError(f"{field} must be a mapping")
    name = component.get("name")
    license_expr = component.get("license")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field}.name must be a non-empty string")
    if not isinstance(license_expr, str) or not license_expr.strip():
        raise ValueError(f"{field}.license must be a non-empty string")
    return name.strip(), license_expr.strip()


def evaluate_gate(components: object, policy: object) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a
    non-empty string ``license`` expression.  A malformed license expression
    is decided as :data:`DENY` with the syntax error as the reason (fail-closed).

    Raises:
        TypeError: When ``components`` is not a list or tuple, or the policy is
            not a mapping of lists.
        ValueError: When a component is malformed, or the policy has unknown
            keys or blank entries.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    normalised = _normalise_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, license_expr = _component_fields(component, index)
        try:
            verdict = _node_verdict(parse_expression(license_expr), normalised)
        except SpdxSyntaxError as error:
            decisions.append(ComponentDecision(name, license_expr, DENY, f"malformed license: {error}"))
            continue
        decisions.append(
            ComponentDecision(name, license_expr, verdict, _reason(verdict))
        )
    return decisions


def _reason(verdict: str) -> str:
    return {
        ALLOW: "license expression is satisfied by the allowlist",
        DENY: "license expression cannot be satisfied without a denied or unlisted license",
        REVIEW: "license expression needs copyleft review",
    }[verdict]

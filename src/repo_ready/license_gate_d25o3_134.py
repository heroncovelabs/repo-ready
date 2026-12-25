"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a tree
using a recursive-descent parser.  Operator precedence is ``WITH`` binds
tightest, then ``AND``, then ``OR``.  Operators are case-sensitive, as SPDX
requires.  Anything malformed raises :class:`LicenseExpressionError`
(fail-closed): unknown operators, unbalanced parentheses, dangling operators,
empty input and a ``WITH`` that is not followed by a license exception id.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to a component inventory.  Each component is a mapping
with a non-empty string ``name`` and a non-empty string ``license`` holding an
SPDX expression.  Every component gets a :class:`ComponentDecision` whose
``status`` is one of :data:`STATUSES`:

- ``"denied"``: the expression can be satisfied only by denylisted licenses,
  or a denylisted license is required by an AND.  Denial wins over everything.
- ``"review"``: the expression needs a copyleft license that is not allowlisted
  and must be reviewed by a human.
- ``"allowed"``: the expression is satisfiable using allowlisted licenses only,
  or with a copyleft license that is explicitly allowlisted.
- ``"unlisted"``: the expression is satisfiable but needs a license that is in
  neither list (and is not copyleft).  Unlisted components fail the gate.

``OR`` is satisfied by any branch that passes, so ``MIT OR GPL-2.0-only`` is
allowed when ``MIT`` is allowlisted even if the GPL branch is denylisted.
The gate passes only when every decision is ``"allowed"``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "REVIEW",
    "STATUSES",
    "UNLISTED",
    "AndNode",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "OrNode",
    "WithNode",
    "evaluate_component",
    "evaluate_inventory",
    "inventory_passes",
    "license_ids",
    "parse_expression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"
UNLISTED = "unlisted"
STATUSES: tuple[str, ...] = (ALLOWED, DENIED, REVIEW, UNLISTED)

#: Operators recognised by the parser.  Anything else that looks like an
#: operator is rejected as an unknown operator.
_OPERATORS = ("AND", "OR", "WITH")

#: SPDX simple license id / exception id characters.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*$")

#: Suffix marking an "or later" license id.
_PLUS = "+"

#: License-id prefixes treated as copyleft for review purposes.
_COPYLEFT_PREFIXES = ("GPL-", "LGPL-", "AGPL-", "MPL-", "EPL-", "CDDL-", "EUPL-", "OSL-", "CC-BY-SA-")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX expression (fail-closed)."""


@dataclass(frozen=True)
class LicenseNode:
    """A simple license id such as ``MIT`` or ``GPL-2.0-or-later``."""

    license_id: str


@dataclass(frozen=True)
class WithNode:
    """A license with an exception, for example ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: "LicenseExpr"
    exception: str


@dataclass(frozen=True)
class AndNode:
    """A conjunction; every operand must be honoured."""

    operands: tuple["LicenseExpr", ...]


@dataclass(frozen=True)
class OrNode:
    """A disjunction; one operand is enough."""

    operands: tuple["LicenseExpr", ...]


LicenseExpr = Union[LicenseNode, WithNode, AndNode, OrNode]


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split an expression into ``(kind, value)`` tokens.

    Kinds are ``"(" ")" "OP" "ID"``.  Words are checked for operator spelling
    here so that ``and`` or ``AND-x`` cannot slip through as license ids.
    """
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append((ch, ch))
            i += 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            word = text[i:j]
            i = j
            if word in _OPERATORS:
                tokens.append(("OP", word))
            elif word.upper() in _OPERATORS or word.lower() in ("and", "or", "with"):
                raise LicenseExpressionError(
                    f"unknown or mis-cased operator {word!r}; SPDX operators are AND, OR and WITH"
                )
            else:
                tokens.append(("ID", word))
    return tokens


# ---------------------------------------------------------------------------
# Recursive-descent parser
#
#   expr     := and_expr ( "OR" and_expr )*
#   and_expr := with_expr ( "AND" with_expr )*
#   with_expr:= primary ( "WITH" EXCEPTION_ID )?
#   primary  := LICENSE_ID "+"? | "(" expr ")"
#
# Because OR is the outermost rule, AND binds tighter than OR, and WITH binds
# tighter than AND.  Operators of the same kind are flattened.
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _expect_end(self) -> None:
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(f"unexpected {token[1]!r} at token {self._pos + 1}")

    def parse(self) -> LicenseExpr:
        node = self._or_expr()
        self._expect_end()
        return node

    def _or_expr(self) -> LicenseExpr:
        operands = [self._and_expr()]
        while self._peek() == ("OP", "OR"):
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> LicenseExpr:
        operands = [self._with_expr()]
        while self._peek() == ("OP", "AND"):
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _with_expr(self) -> LicenseExpr:
        primary = self._primary()
        if self._peek() == ("OP", "WITH"):
            self._advance()
            token = self._peek()
            if token is None or token[0] != "ID":
                raise LicenseExpressionError("WITH must be followed by a license exception id")
            self._advance()
            if not _ID_RE.match(token[1]) or token[1].endswith(_PLUS):
                raise LicenseExpressionError(f"invalid license exception id {token[1]!r}")
            if isinstance(primary, (AndNode, OrNode, WithNode)) or _is_compound(primary):
                raise LicenseExpressionError("WITH may only follow a simple license id")
            return WithNode(primary, token[1])
        return primary

    def _primary(self) -> LicenseExpr:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        kind, value = token
        if kind == "(":
            self._advance()
            node = self._or_expr()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise LicenseExpressionError("unbalanced parentheses: missing ')'")
            self._advance()
            return node
        if kind == ")":
            raise LicenseExpressionError("unbalanced parentheses: unexpected ')'")
        if kind == "OP":
            raise LicenseExpressionError(f"operator {value!r} is missing a left operand")
        self._advance()
        return LicenseNode(_validate_license_id(value))


def _is_compound(node: object) -> bool:
    """True for a parenthesised compound such as ``(MIT OR X)`` after parsing."""
    return isinstance(node, (AndNode, OrNode))


def _validate_license_id(value: str) -> str:
    base = value[:-1] if value.endswith(_PLUS) else value
    if not _ID_RE.match(base):
        raise LicenseExpressionError(f"invalid license id {value!r}")
    return value


# ---------------------------------------------------------------------------
# Public parsing API
# ---------------------------------------------------------------------------

def parse_expression(text: object) -> LicenseExpr:
    """Parse an SPDX license expression into a tree.

    Raises:
        LicenseExpressionError: When ``text`` is not a string, is empty or blank,
            or is malformed in any way (unknown operator, unbalanced
            parentheses, dangling operator, bad ids, ``WITH`` misuse).
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise LicenseExpressionError("expression must not be empty")
    return _Parser(_tokenize(text)).parse()


def license_ids(node: LicenseExpr) -> frozenset[str]:
    """Return every license id used in ``node``, ignoring exceptions."""
    if isinstance(node, LicenseNode):
        return frozenset({node.license_id})
    if isinstance(node, WithNode):
        return license_ids(node.license)
    ids: set[str] = set()
    for operand in node.operands:
        ids |= license_ids(operand)
    return frozenset(ids)


# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------

#: Severity ranks; a higher rank is worse.  AND takes the worst operand and
#: OR takes the best operand.
_RANK = {ALLOWED: 0, REVIEW: 1, UNLISTED: 2, DENIED: 3}


def _check_names(value: object, name: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of license ids")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
        result.add(item.strip())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review policy.

    ``allowlist`` and ``denylist`` hold SPDX license ids.  A license id on both
    lists is rejected at construction.  Any copyleft license (GPL, LGPL, AGPL,
    MPL, EPL, CDDL, EUPL, OSL, CC-BY-SA families) that is not allowlisted needs
    review.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        allow = _check_names(self.allowlist, "allowlist")
        deny = _check_names(self.denylist, "denylist")
        overlap = allow & deny
        if overlap:
            raise ValueError(f"license ids on both allowlist and denylist: {sorted(overlap)}")
        object.__setattr__(self, "allowlist", allow)
        object.__setattr__(self, "denylist", deny)

    def classify(self, license_id: str) -> str:
        """Return the status of one simple license id (denylist wins)."""
        base = license_id[:-1] if license_id.endswith(_PLUS) else license_id
        if license_id in self.denylist or base in self.denylist:
            return DENIED
        if license_id in self.allowlist or base in self.allowlist:
            return ALLOWED
        if base.startswith(_COPYLEFT_PREFIXES):
            return REVIEW
        return UNLISTED


def _node_status(node: LicenseExpr, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseNode):
        return policy.classify(node.license_id)
    if isinstance(node, WithNode):
        # A denylisted exception poisons the whole license.
        if node.exception in policy.denylist:
            return DENIED
        return _node_status(node.license, policy)
    statuses = [_node_status(operand, policy) for operand in node.operands]
    if isinstance(node, AndNode):
        return max(statuses, key=_RANK.__getitem__)
    return min(statuses, key=_RANK.__getitem__)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    expression: str
    status: str
    licenses: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.status == ALLOWED

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "status": self.status,
            "licenses": list(self.licenses),
        }


def evaluate_component(name: object, expression: object, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one component's SPDX ``expression`` against ``policy``.

    Raises:
        ValueError: When ``name`` is not a non-empty string.
        LicenseExpressionError: When ``expression`` is malformed.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    tree = parse_expression(expression)
    return ComponentDecision(
        name=name.strip(),
        expression=expression.strip(),
        status=_node_status(tree, policy),
        licenses=tuple(sorted(license_ids(tree))),
    )


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Evaluate every component of an inventory, in input order.

    Each component is a mapping with ``name`` and ``license`` keys.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a component is not a mapping.
        ValueError: When a component lacks a valid ``name`` or ``license``.
        LicenseExpressionError: When a component's license expression is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"components[{index}] must be a mapping")
        if "license" not in component:
            raise ValueError(f"components[{index}] is missing 'license'")
        decisions.append(evaluate_component(component.get("name"), component.get("license"), policy))
    return decisions


def inventory_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """True when every decision is ``allowed``.  An empty inventory passes."""
    return all(decision.status == ALLOWED for decision in decisions)

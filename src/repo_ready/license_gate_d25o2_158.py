"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 AND BSD-3-Clause)"`` into a small AST using a
recursive-descent parser.  Operator precedence follows SPDX: ``WITH`` binds
tightest (it attaches an exception to a single license id), then ``AND``, then
``OR``.  Operators are case-sensitive upper-case keywords, as the SPDX spec
requires.  Anything that does not parse raises :class:`SpdxSyntaxError`
(fail-closed): unknown operators, unbalanced parentheses, dangling operators
and empty input are all rejected.

:func:`evaluate_component` applies a :class:`LicensePolicy` to one component
(``name`` plus an SPDX ``license`` expression).  :func:`evaluate_inventory`
applies it to a list of components.  Decisions are one of :data:`ALLOW`,
:data:`DENY`, :data:`REVIEW` or :data:`INVALID`.

Policy semantics (per component, evaluated on the parsed expression):

- A license id is *denied* when it is in ``denylist``; a license id is
  *allowed* when it is in ``allowlist``.  An id in neither list is *unlisted*.
- ``OR`` is satisfied when any branch is satisfied, ``AND`` when all are.
  Choosing a denied branch of an ``OR`` is not a violation while another
  branch is usable, so the expression is only denied when no branch can be
  used.
- A license id that is copyleft (``copyleft_ids``) and not explicitly
  allowed requires human review.
- A component whose expression is malformed is reported as ``INVALID``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "INVALID",
    "REVIEW",
    "ComponentDecision",
    "LicensePolicy",
    "SpdxSyntaxError",
    "And",
    "Leaf",
    "Or",
    "With",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
    "policy_from_lists",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
INVALID = "invalid"

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")
_LICENSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*(?::[A-Za-z0-9.\-+]+)?$")
_EXCEPTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*$")


class SpdxSyntaxError(ValueError):
    """Raised for any malformed, empty or unknown-operator SPDX expression."""


@dataclass(frozen=True)
class Leaf:
    """A single license id, optionally with a ``+`` or-later suffix kept in ``license_id``."""

    license_id: str


@dataclass(frozen=True)
class With:
    """A license id qualified by an SPDX exception id."""

    license_id: str
    exception: str


@dataclass(frozen=True)
class And:
    """Conjunction of two or more operands."""

    operands: tuple[Any, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction of two or more operands."""

    operands: tuple[Any, ...]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character at offset {position}")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr ('OR' and_expr)*."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Any:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _or_expr(self) -> Any:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Any:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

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
        if not _LICENSE_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in (")", "(") or exception in _OPERATORS or not _EXCEPTION_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception id {exception!r} in {self._text!r}")
            return With(token, exception)
        return Leaf(token)


def parse_expression(text: object) -> Any:
    """Parse an SPDX license expression into a :class:`Leaf`, :class:`With`, :class:`And` or :class:`Or` tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-empty string or is malformed.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(_tokenize(text), text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review ids (compared exactly)."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component: ``decision`` is ALLOW, DENY, REVIEW or INVALID."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


# Leaf states.  A license id is DENY when denylisted, ALLOW when allowlisted,
# REVIEW when copyleft or unlisted (unknown ids fail closed to human review).
def _leaf_state(license_id: str, policy: LicensePolicy, reasons: list[str]) -> str:
    if license_id in policy.denylist:
        reasons.append(f"{license_id} is denylisted")
        return DENY
    if license_id in policy.allowlist:
        return ALLOW
    if license_id in policy.copyleft_ids:
        reasons.append(f"{license_id} is copyleft and needs review")
        return REVIEW
    reasons.append(f"{license_id} is not on the allowlist")
    return REVIEW


def _state(node: Any, policy: LicensePolicy, reasons: list[str]) -> str:
    if isinstance(node, (Leaf, With)):
        return _leaf_state(node.license_id, policy, reasons)
    states = [_state(operand, policy, reasons) for operand in node.operands]
    if isinstance(node, And):
        # Every branch must be usable: any denial denies, otherwise any review needs review.
        if DENY in states:
            return DENY
        return REVIEW if REVIEW in states else ALLOW
    # Or: one usable branch is enough; deny only when every branch is denied.
    if ALLOW in states:
        return ALLOW
    return REVIEW if REVIEW in states else DENY


def _require_policy(policy: object) -> None:
    if not isinstance(policy, LicensePolicy):
        raise TypeError(f"policy must be a LicensePolicy, got {type(policy).__name__}")


def evaluate_component(name: object, expression: object, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component from its SPDX ``expression`` under ``policy``.

    A malformed or empty expression, or a blank ``name``, yields an ``INVALID``
    decision instead of raising, so inventories are always fully reported.

    Raises:
        TypeError: When ``policy`` is not a :class:`LicensePolicy`.
    """
    _require_policy(policy)
    label = name.strip() if isinstance(name, str) else ""
    text = expression if isinstance(expression, str) else ""
    if not label:
        return ComponentDecision(str(name), text, INVALID, ("component name must be a non-empty string",))
    try:
        tree = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(label, text, INVALID, (str(error),))
    reasons: list[str] = []
    state = _state(tree, policy, reasons)
    decision = {ALLOW: ALLOW, DENY: DENY, REVIEW: REVIEW}[state]
    if decision == ALLOW:
        reasons = []
    return ComponentDecision(label, text, decision, tuple(reasons))


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Decide every component of ``components``, preserving input order.

    Each component is a mapping with ``name`` and ``license`` keys.  A component
    that is not a mapping, or lacks those keys, is reported as ``INVALID``.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy``
            is not a :class:`LicensePolicy`.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    _require_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(
                    f"components[{index}]", "", INVALID, (f"components[{index}] must be a mapping",)
                )
            )
            continue
        decisions.append(evaluate_component(component.get("name"), component.get("license"), policy))
    return decisions


def policy_from_lists(
    allowlist: Iterable[str] = (),
    denylist: Iterable[str] = (),
    copyleft_ids: Iterable[str] = (),
) -> LicensePolicy:
    """Build a :class:`LicensePolicy` from iterables of license ids."""
    return LicensePolicy(
        allowlist=frozenset(allowlist),
        denylist=frozenset(denylist),
        copyleft_ids=frozenset(copyleft_ids),
    )

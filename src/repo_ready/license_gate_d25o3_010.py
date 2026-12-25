"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an AST
using a recursive-descent parser.  Operator precedence is ``WITH`` binds to a
single license id, ``AND`` binds tighter than ``OR``, and parentheses group.
Operators are case-sensitive as in the SPDX specification (``AND``, ``OR``,
``WITH``).  Anything malformed raises :class:`SpdxSyntaxError`; fail-closed
means an unparseable expression is never treated as acceptable.

:func:`evaluate_component` checks one component's license expression against
a policy made of an allowlist, a denylist and a copyleft-review list.
:func:`evaluate_inventory` applies that to a whole inventory and returns one
:class:`ComponentDecision` per component, in input order.

A component's expression is evaluated to a set of licenses it may be used
under: an ``OR`` offers a choice (any side satisfying the policy is enough),
an ``AND`` needs every side.  The decision is:

- ``"deny"``  when the expression is malformed, or no admissible choice
  remains (every choice contains a denied license, or a license outside the
  allowlist).
- ``"review"`` when an admissible choice exists but every admissible choice
  contains a copyleft license that requires review.
- ``"allow"`` otherwise.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "LicensePolicy",
    "SpdxSyntaxError",
    "build_policy",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

_OPERATORS = ("AND", "OR", "WITH")
_LICENSE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+:")


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``(kind, value)`` tokens.

    Kinds are ``"ID"`` (license id or exception id), ``"OP"`` (AND/OR/WITH),
    ``"("`` and ``")"``.  Any other word-like token that is not a known
    operator is still an identifier here; the parser rejects it where it does
    not belong, so an operator-looking typo such as ``"ANDD"`` is reported
    as an unknown identifier, and a lower-case ``and`` as an unknown operator.
    """
    tokens: list[tuple[str, str]] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in "()":
            tokens.append((char, char))
            index += 1
            continue
        if char in _LICENSE_CHARS:
            start = index
            while index < length and text[index] in _LICENSE_CHARS:
                index += 1
            word = text[start:index]
            if word in _OPERATORS:
                tokens.append(("OP", word))
            elif word.upper() in _OPERATORS:
                raise SpdxSyntaxError(f"unknown operator {word!r}; expected uppercase AND, OR or WITH")
            else:
                tokens.append(("ID", word))
            continue
        raise SpdxSyntaxError(f"unexpected character {char!r} at position {index}")
    return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by ``WITH`` an exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any one operand."""

    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Recursive-descent parser
#
# expression := and_expr ( "OR" and_expr )*
# and_expr   := primary ( "AND" primary )*
# primary    := "(" expression ")" | license [ "WITH" exception ]
#
# Operators are left-associative.  WITH is only valid directly after a
# license id, and the exception must be a bare identifier.
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SpdxSyntaxError:
        return SpdxSyntaxError(f"{message} in expression {self._text!r}")

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token is not None:
            raise self._fail(f"unexpected {token[1]!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while (token := self._peek()) is not None and token == ("OP", "OR"):
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._primary()
        while (token := self._peek()) is not None and token == ("OP", "AND"):
            self._advance()
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is None:
            raise self._fail("expected a license id or '('")
        if token[0] == "(":
            self._advance()
            node = self._expression()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise self._fail("missing closing ')'")
            self._advance()
            return node
        if token[0] != "ID":
            raise self._fail(f"expected a license id, found {token[1]!r}")
        self._advance()
        exception: str | None = None
        following = self._peek()
        if following == ("OP", "WITH"):
            self._advance()
            exc = self._peek()
            if exc is None or exc[0] != "ID":
                raise self._fail("expected an exception id after WITH")
            self._advance()
            exception = exc[1]
        return License(token[1], exception)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: When ``text`` is not a string, is empty or blank,
            contains unknown characters or an unknown operator, has unbalanced
            parentheses, a dangling operator, or a misplaced ``WITH``.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------

#: Copyleft licenses that need human review by default.
DEFAULT_REVIEW: frozenset[str] = frozenset(
    {"GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later", "AGPL-3.0-only", "AGPL-3.0-or-later"}
)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist (``None`` means any license), denylist and review list."""

    allow: frozenset[str] | None
    deny: frozenset[str]
    review: frozenset[str]


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component.

    ``decision`` is ``"allow"``, ``"review"`` or ``"deny"``.  ``licenses`` lists
    the license ids of the chosen admissible option (sorted), or of all ids in
    the expression when nothing is admissible.  ``reason`` explains the verdict.
    """

    name: str
    expression: str
    decision: str
    licenses: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _names(value: object, name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of license ids")
    result = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        result.add(item.strip())
    return frozenset(result)


def build_policy(
    allow: Iterable[str] | None = None,
    deny: Iterable[str] | None = None,
    review: Iterable[str] | None = None,
) -> LicensePolicy:
    """Build a :class:`LicensePolicy`.

    ``allow=None`` admits every license that is not denied.  ``review``
    defaults to :data:`DEFAULT_REVIEW` when omitted.

    Raises:
        TypeError: When a list is not an iterable of license ids.
        ValueError: When an entry is blank or not a string.
    """
    allow_set = None if allow is None else _names(allow, "allow")
    deny_set = _names(deny, "deny")
    review_set = DEFAULT_REVIEW if review is None else _names(review, "review")
    if allow_set is not None and deny_set & allow_set:
        overlap = ", ".join(sorted(deny_set & allow_set))
        raise ValueError(f"licenses cannot be both allowed and denied: {overlap}")
    return LicensePolicy(allow=allow_set, deny=deny_set, review=review_set)


def _choices(node: Node) -> list[frozenset[str]]:
    """Return every license set the expression can be satisfied with.

    ``OR`` contributes alternatives, ``AND`` combines every pair of choices.
    """
    if isinstance(node, License):
        return [frozenset({node.license_id})]
    if isinstance(node, Or):
        return _choices(node.left) + _choices(node.right)
    left = _choices(node.left)
    right = _choices(node.right)
    return [a | b for a in left for b in right]


def _ids(node: Node) -> set[str]:
    if isinstance(node, License):
        return {node.license_id}
    return _ids(node.left) | _ids(node.right)


def evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one component's license ``expression`` against ``policy``.

    Malformed expressions are denied (fail-closed) rather than raising.

    Raises:
        ValueError: When ``name`` is blank or not a string.
        TypeError: When ``policy`` is not a :class:`LicensePolicy`.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, str(expression), DENY, (), f"malformed expression: {error}")

    admissible: list[frozenset[str]] = []
    for option in _choices(node):
        if option & policy.deny:
            continue
        if policy.allow is not None and not option <= policy.allow:
            continue
        admissible.append(option)

    if not admissible:
        blocked = sorted(_ids(node))
        if policy.allow is None:
            reason = "every option contains a denied license"
        else:
            reason = "no option is fully allowed by policy"
        return ComponentDecision(name, expression, DENY, tuple(blocked), reason)

    # Prefer the admissible option with the fewest review-required licenses.
    best = min(admissible, key=lambda option: (len(option & policy.review), sorted(option)))
    if best & policy.review:
        reasons = ", ".join(sorted(best & policy.review))
        return ComponentDecision(
            name, expression, REVIEW, tuple(sorted(best)), f"copyleft license requires review: {reasons}"
        )
    return ComponentDecision(name, expression, ALLOW, tuple(sorted(best)), "all licenses permitted")


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Evaluate every component of an inventory, keeping input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` holding its SPDX expression.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a component
            is not a mapping, or ``policy`` is not a :class:`LicensePolicy`.
        ValueError: When a component lacks a valid ``name`` or ``license``.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    results: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"components[{index}] must be a mapping")
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        if not isinstance(expression, str):
            raise ValueError(f"components[{index}].license must be a string")
        results.append(evaluate_component(name, expression, policy))
    return results

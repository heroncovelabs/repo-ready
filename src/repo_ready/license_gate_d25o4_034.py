"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` applies a
:class:`LicensePolicy` to one expression and :func:`evaluate_components` gates a
whole component inventory.

Grammar, from loosest to tightest binding::

    or      = and *( "OR" and )
    and     = primary *( "AND" primary )
    primary = "(" or ")" / simple [ "WITH" exception ]
    simple  = license-id ["+"] / ["DocumentRef-" id ":"] "LicenseRef-" id
    exception = exception-id / ["DocumentRef-" id ":"] "AdditionRef-" id

Operators are written all upper case or all lower case and need whitespace on
both sides.  License and exception ids match case-insensitively; ``LicenseRef``
and ``AdditionRef`` references match case-sensitively.

Each license term gets one of the :data:`DECISIONS`.  The first rule that
applies wins:

1. listed in ``deny``: ``deny``;
2. listed in ``review`` (the copyleft-review list): ``review``;
3. listed in ``allow``: ``allow``;
4. otherwise: ``deny``.

``X+`` also matches entries for ``X``.  For ``X WITH E``, a ``deny`` entry for
either ``X`` or ``X WITH E`` denies; otherwise a ``review`` or ``allow`` entry
for ``X WITH E`` decides; otherwise the unlisted exception gives ``review`` when
``X`` is listed in ``review`` or ``allow``, and ``deny`` when it is not.
``AND`` takes the most restrictive operand and ``OR`` the least restrictive.

Deliberate limits: identifiers are checked for syntax only, not against the
SPDX license list (an unlisted identifier is denied); deprecated and current
spellings such as ``GPL-2.0+`` and ``GPL-2.0-or-later`` are not aliases;
``NONE`` and ``NOASSERTION`` get no special treatment; expressions are limited
to :data:`MAX_EXPRESSION_LENGTH` characters and :data:`MAX_NESTING_DEPTH`
levels of parentheses.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NoReturn, Union

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "InventoryError",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "PolicyError",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_WHITESPACE = " \t\r\n"
_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|(?P<token>[()]|[A-Za-z0-9.:+-]+)")
_ID = re.compile(r"[A-Za-z0-9.-]+")
_LICENSE_REF = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+")
_ADDITION_REF = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?AdditionRef-[A-Za-z0-9.-]+")
_RESERVED = frozenset({"and", "or", "with"})


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed, too large or uses an unknown operator."""


class PolicyError(ValueError):
    """A policy entry is not a single license, optionally ``WITH`` an exception."""


class InventoryError(ValueError):
    """A component inventory or a report record has invalid content."""


def _is_plain_id(text: str) -> bool:
    return (
        _ID.fullmatch(text) is not None
        and text.lower() not in _RESERVED
        and not text.startswith(("LicenseRef-", "AdditionRef-"))
    )


def _is_license(text: str) -> bool:
    return _is_plain_id(text) or _LICENSE_REF.fullmatch(text) is not None


def _is_exception(text: str) -> bool:
    return _is_plain_id(text) or _ADDITION_REF.fullmatch(text) is not None


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" (``+``) and ``WITH`` an exception.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for an invalid license or exception, or ``+`` on a ``LicenseRef``.
    """

    license: str
    or_later: bool = False
    exception: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.license, str) or not isinstance(self.or_later, bool):
            raise TypeError("license must be a string and or_later a bool")
        if self.exception is not None and not isinstance(self.exception, str):
            raise TypeError("exception must be a string or None")
        if not _is_license(self.license):
            raise LicenseExpressionError(f"invalid license identifier {self.license!r}")
        if self.or_later and not _is_plain_id(self.license):
            raise LicenseExpressionError(f"'+' is not allowed on {self.license!r}")
        if self.exception is not None and not _is_exception(self.exception):
            raise LicenseExpressionError(f"invalid exception identifier {self.exception!r}")


def _check_operands(operands: object) -> None:
    if not isinstance(operands, tuple) or not all(
        isinstance(item, (LicenseTerm, AndExpression, OrExpression)) for item in operands
    ):
        raise TypeError("operands must be a tuple of expression nodes")
    if len(operands) < 2:
        raise LicenseExpressionError("an operator needs at least two operands")


@dataclass(frozen=True)
class AndExpression:
    """Every operand applies.

    Raises ``TypeError`` unless ``operands`` is a tuple of nodes and
    :class:`LicenseExpressionError` for fewer than two.
    """

    operands: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen.

    Raises ``TypeError`` unless ``operands`` is a tuple of nodes and
    :class:`LicenseExpressionError` for fewer than two.
    """

    operands: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


Node = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int


class _Parser:
    """Recursive-descent parser over the tokens of one expression."""

    def __init__(self, expression: str) -> None:
        self._source = expression
        self._tokens: list[_Token] = []
        self._index = 0
        position = 0
        while position < len(expression):
            match = _TOKEN.match(expression, position)
            if match is None:
                raise LicenseExpressionError(
                    f"invalid character {expression[position]!r} at position {position}"
                )
            if match.group("token"):
                self._tokens.append(_Token(match.group("token"), position, match.end()))
            position = match.end()

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("license expression is empty")
        node = self._or(0)
        if self._index < len(self._tokens):
            self._fail_unexpected(self._tokens[self._index])
        return node

    def _or(self, depth: int) -> Node:
        operands = [self._and(depth)]
        while self._operator("OR"):
            operands.append(self._and(depth))
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and(self, depth: int) -> Node:
        operands = [self._primary(depth)]
        while self._operator("AND"):
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self, depth: int) -> Node:
        token = self._next("a license")
        if token.text == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise LicenseExpressionError(
                    f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels"
                )
            node = self._or(depth + 1)
            closing = self._next("')'")
            if closing.text != ")":
                self._fail_unexpected(closing)
            return node
        or_later = token.text.endswith("+")
        name = token.text[:-1] if or_later else token.text
        if not _is_license(name):
            raise LicenseExpressionError(
                f"expected a license at position {token.start}, found {token.text!r}"
            )
        exception = None
        if self._operator("WITH"):
            exception = self._next("an exception").text
        return LicenseTerm(name, or_later, exception)

    def _next(self, expected: str) -> _Token:
        if self._index >= len(self._tokens):
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return self._tokens[self._index - 1]

    def _operator(self, keyword: str) -> bool:
        """Consume ``keyword`` if it is the next token."""
        if self._index >= len(self._tokens):
            return False
        token = self._tokens[self._index]
        if token.text not in (keyword, keyword.lower()):
            return False
        before = self._source[token.start - 1 : token.start]
        after = self._source[token.end : token.end + 1]
        if not before or before not in _WHITESPACE or (after and after not in _WHITESPACE):
            raise LicenseExpressionError(
                f"operator {token.text!r} at position {token.start} needs surrounding whitespace"
            )
        self._index += 1
        return True

    def _fail_unexpected(self, token: _Token) -> NoReturn:
        if token.text in ("(", ")") or token.text in ("AND", "OR", "WITH", "and", "or", "with"):
            kind = "unexpected token"
        else:
            kind = "unknown operator"
        raise LicenseExpressionError(f"{kind} {token.text!r} at position {token.start}")


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a tree of nodes.

    Chains of one operator become a single node with several operands.

    Raises:
        TypeError: ``expression`` is not a string.
        LicenseExpressionError: it is empty, malformed, uses an unknown
            operator, or exceeds the length or nesting limit.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    return _Parser(expression).parse()


def _key(identifier: str) -> str:
    """Return the matching key: references keep their case, other ids do not."""
    if _LICENSE_REF.fullmatch(identifier) or _ADDITION_REF.fullmatch(identifier):
        return identifier
    return identifier.lower()


def _term_keys(term: LicenseTerm) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the policy keys of the bare license and of its ``WITH`` pair."""
    base = _key(term.license)
    licenses = (base + "+", base) if term.or_later else (base,)
    if term.exception is None:
        return licenses, ()
    return licenses, tuple(f"{item} WITH {_key(term.exception)}" for item in licenses)


def _entries(field: str, values: object) -> frozenset[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise TypeError(f"{field} must be a list, tuple, set or frozenset of strings")
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"every {field} entry must be a string")
    entries = set()
    for value in sorted(values):
        try:
            node = parse_expression(value)
        except LicenseExpressionError as error:
            raise PolicyError(f"invalid {field} entry {value!r}: {error}") from error
        if not isinstance(node, LicenseTerm):
            raise PolicyError(f"{field} entry {value!r} must not use AND or OR")
        licenses, pairs = _term_keys(node)
        entries.add((pairs or licenses)[0])
    return frozenset(entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Each entry is one license, optionally ``WITH`` an exception.  Entries are
    stored as normalised matching keys.  Any list may be empty; an entirely
    empty policy denies everything.  A license on several lists takes the most
    restrictive one.

    Raises:
        TypeError: a list is not a list, tuple or set, or an entry is not a string.
        PolicyError: an entry is empty, malformed or uses ``AND``/``OR``.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "review"):
            object.__setattr__(self, field, _entries(field, getattr(self, field)))


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for one term."""
    licenses, pairs = _term_keys(term)
    text = term.license + ("+" if term.or_later else "")
    if term.exception is not None:
        text += f" WITH {term.exception}"
    if not policy.deny.isdisjoint(licenses + pairs):
        return "deny", f"{text}: on the denylist"
    exact = pairs or licenses
    if not policy.review.isdisjoint(exact):
        return "review", f"{text}: on the copyleft-review list"
    if not policy.allow.isdisjoint(exact):
        return "allow", f"{text}: on the allowlist"
    if pairs and not (policy.allow | policy.review).isdisjoint(licenses):
        return "review", f"{text}: exception is not listed"
    return "deny", f"{text}: not on any list"


def _decide(node: Node, policy: LicensePolicy, reasons: list[str]) -> str:
    """Return the decision for ``node``, appending one reason per term."""
    if isinstance(node, LicenseTerm):
        decision, reason = _decide_term(node, policy)
        reasons.append(reason)
        return decision
    choose = max if isinstance(node, AndExpression) else min
    return choose(
        [_decide(operand, policy, reasons) for operand in node.operands], key=DECISIONS.index
    )


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return the :data:`DECISIONS` entry for ``expression`` under ``policy``.

    Raises:
        TypeError: ``expression`` is not a string or ``policy`` not a
            :class:`LicensePolicy`.
        LicenseExpressionError: the expression is invalid.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _decide(parse_expression(expression), policy, [])


def _check_text(field: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise InventoryError(f"{field} must not be empty")


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component, with one reason per distinct term.

    Raises ``TypeError`` for wrong types and :class:`InventoryError` for blank
    text, empty ``reasons`` or a decision outside :data:`DECISIONS`.
    """

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_text("name", self.name)
        _check_text("expression", self.expression)
        _check_text("decision", self.decision)
        if self.decision not in DECISIONS:
            raise InventoryError(f"unknown decision {self.decision!r}")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple")
        if not self.reasons:
            raise InventoryError("reasons must not be empty")
        for reason in self.reasons:
            _check_text("reason", reason)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions and the overall gate result.

    Raises ``TypeError`` unless ``components`` is a tuple of
    :class:`ComponentDecision` and :class:`InventoryError` when it is empty.
    """

    components: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.components, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.components
        ):
            raise TypeError("components must be a tuple of ComponentDecision")
        if not self.components:
            raise InventoryError("components must not be empty")

    @property
    def decision(self) -> str:
        """The most restrictive component decision."""
        return max((item.decision for item in self.components), key=DECISIONS.index)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "components": [item.to_dict() for item in self.components],
        }


def evaluate_components(components: object, policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against ``policy``.

    ``components`` is a mapping of name to license expression, or a list or
    tuple of ``(name, expression)`` tuples or lists.  It must not be empty, so
    that a missing inventory cannot pass the gate.  Repeated names (several
    versions, say) are each evaluated.  The result is sorted by name, then
    expression.

    Raises:
        TypeError: a wrong type for the inventory, an entry, a name, an
            expression or ``policy``.
        InventoryError: an empty inventory, a blank name or an entry that is
            not a pair.
        LicenseExpressionError: any component has an invalid expression; the
            message names the component and no report is returned.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if isinstance(components, Mapping):
        items: list[object] = list(components.items())
    elif isinstance(components, (list, tuple)):
        items = list(components)
    else:
        raise TypeError("components must be a mapping, list or tuple")
    if not items:
        raise InventoryError("component inventory is empty")
    pairs: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, (tuple, list)):
            raise TypeError("each component must be a (name, expression) pair")
        if len(item) != 2:
            raise InventoryError("each component must be a (name, expression) pair")
        name, expression = item
        _check_text("component name", name)
        if not isinstance(expression, str):
            raise TypeError(f"{name}: license expression must be a string")
        pairs.append((name, expression))
    decisions = []
    for name, expression in sorted(pairs):
        reasons: list[str] = []
        try:
            decision = _decide(parse_expression(expression), policy, reasons)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"component {name!r}: {error}") from error
        decisions.append(
            ComponentDecision(name, expression, decision, tuple(dict.fromkeys(reasons)))
        )
    return GateReport(tuple(decisions))

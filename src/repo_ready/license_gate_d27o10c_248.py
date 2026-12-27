"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx_expression` is a recursive-descent
parser for SPDX license expressions.  Grammar (``AND`` binds tighter than
``OR``, parentheses group, ``WITH`` attaches an exception to a license id)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id

Malformed expressions raise :class:`SPDXSyntaxError`; an operator-like word
that is not a valid operator (``XOR``, ``and``) raises
:class:`UnknownOperatorError`.  Both derive from :class:`SPDXExpressionError`.

:func:`evaluate_inventory` checks component records against a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review) and returns a
:class:`ComponentDecision` per component.  Every component gets exactly one
decision: ``allow``, ``review`` or ``deny``.  Missing, non-string or malformed
licenses are denied (fail-closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Mapping, Optional, Tuple, Union

OPERATORS = ("AND", "OR", "WITH")
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

DEFAULT_COPYLEFT = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
        "EPL-1.0",
        "EPL-2.0",
        "EUPL-1.2",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
    }
)

# Node shapes: ("id", license), ("with", license, exception),
# ("and", left, right), ("or", left, right).
Node = Tuple

Predicate = Callable[[str, Optional[str]], bool]


class SPDXExpressionError(ValueError):
    """Base error for SPDX license expressions."""


class SPDXSyntaxError(SPDXExpressionError):
    """The expression is malformed."""


class UnknownOperatorError(SPDXSyntaxError):
    """An operator-like word that is not a supported SPDX operator."""


_LICENSE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+\-:_]*")


def _tokenize(text: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char == "(":
            tokens.append(("LP", char))
            pos += 1
        elif char == ")":
            tokens.append(("RP", char))
            pos += 1
        else:
            match = _LICENSE_RE.match(text, pos)
            if match is None:
                raise SPDXSyntaxError(f"unexpected character {char!r} at position {pos}")
            word = match.group(0)
            if word in OPERATORS:
                tokens.append(("OP", word))
            elif word.upper() in OPERATORS:
                raise UnknownOperatorError(f"unknown operator {word!r}; SPDX operators are uppercase")
            else:
                tokens.append(("ID", word))
            pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: List[Tuple[str, str]]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> Optional[Tuple[str, str]]:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> Tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SPDXSyntaxError("unexpected end of expression")
        self._index += 1
        return token

    def _is_op(self, op: str) -> bool:
        token = self._peek()
        return token is not None and token == ("OP", op)

    def parse(self) -> Node:
        node = self._parse_or()
        leftover = self._peek()
        if leftover is not None:
            self._reject_leftover(leftover)
        return node

    def _reject_leftover(self, token: Tuple[str, str]) -> None:
        if token[0] == "ID":
            raise UnknownOperatorError(f"expected an operator, found {token[1]!r}")
        if token[0] == "OP":
            raise SPDXSyntaxError(f"operator {token[1]!r} without a left operand")
        raise SPDXSyntaxError(f"unexpected {token[1]!r}")

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._is_op("OR"):
            self._index += 1
            node = ("or", node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._is_op("AND"):
            self._index += 1
            node = ("and", node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._is_op("WITH"):
            if node[0] != "id":
                raise SPDXSyntaxError("WITH must follow a license id, not a parenthesised expression")
            self._index += 1
            kind, value = self._next()
            if kind != "ID":
                raise SPDXSyntaxError(f"expected an exception id after WITH, found {value!r}")
            node = ("with", node[1], value)
        return node

    def _parse_primary(self) -> Node:
        kind, value = self._next()
        if kind == "LP":
            node = self._parse_or()
            token = self._peek()
            if token is None:
                raise SPDXSyntaxError("missing ')'")
            if token[0] != "RP":
                self._reject_leftover(token)
            self._index += 1
            return node
        if kind == "ID":
            return ("id", value)
        if kind == "OP":
            raise SPDXSyntaxError(f"operator {value!r} without a left operand")
        raise SPDXSyntaxError(f"unexpected {value!r}")


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an expression tree.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unsupported operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"expression must be a string, not {type(text).__name__}")
    if not text.strip():
        raise SPDXSyntaxError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def evaluate_spdx_expression(expression: Union[str, Node], predicate: Predicate) -> bool:
    """Evaluate an expression where ``predicate(license_id, exception)`` says
    whether a single license (optionally with an exception) is satisfied.

    ``AND`` requires both operands, ``OR`` requires one.
    """
    node = parse_spdx_expression(expression) if isinstance(expression, str) else expression
    kind = node[0]
    if kind == "id":
        return bool(predicate(node[1], None))
    if kind == "with":
        return bool(predicate(node[1], node[2]))
    if kind == "and":
        return evaluate_spdx_expression(node[1], predicate) and evaluate_spdx_expression(node[2], predicate)
    if kind == "or":
        return evaluate_spdx_expression(node[1], predicate) or evaluate_spdx_expression(node[2], predicate)
    raise SPDXSyntaxError(f"unknown expression node {kind!r}")


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets.

    An empty ``allowlist`` disables the allowlist check.  Entries are license
    ids, or ``"id WITH exception"`` to scope an entry to one exception.
    """

    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft: frozenset = DEFAULT_COPYLEFT


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reasons: Tuple[str, ...] = field(default_factory=tuple)


def _matches(entries: frozenset, license_id: str, exception: Optional[str]) -> bool:
    if license_id in entries:
        return True
    return exception is not None and f"{license_id} WITH {exception}" in entries


def _decide(name: str, version: str, license_text: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(license_text, str) or not license_text.strip():
        return ComponentDecision(name, version, "", DENY, ("missing or non-string license",))
    try:
        node = parse_spdx_expression(license_text)
    except SPDXExpressionError as exc:
        return ComponentDecision(name, version, license_text, DENY, (f"invalid SPDX expression: {exc}",))

    deny_reasons: List[str] = []
    review_reasons: List[str] = []
    if policy.allowlist and not evaluate_spdx_expression(
        node, lambda lid, exc: _matches(policy.allowlist, lid, exc)
    ):
        deny_reasons.append("license not in allowlist")
    if policy.denylist and not evaluate_spdx_expression(
        node, lambda lid, exc: not _matches(policy.denylist, lid, exc)
    ):
        deny_reasons.append("license is denylisted")
    if policy.copyleft and not evaluate_spdx_expression(
        node, lambda lid, exc: lid not in policy.copyleft
    ):
        review_reasons.append("copyleft license requires review")

    if deny_reasons:
        return ComponentDecision(name, version, license_text, DENY, tuple(deny_reasons))
    if review_reasons:
        return ComponentDecision(name, version, license_text, REVIEW, tuple(review_reasons))
    return ComponentDecision(name, version, license_text, ALLOW)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> List[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license``.
    """
    decisions: List[ComponentDecision] = []
    for component in components:
        name = component.get("name")
        version = component.get("version")
        decisions.append(
            _decide(
                name if isinstance(name, str) else "",
                version if isinstance(version, str) else "",
                component.get("license"),
                policy,
            )
        )
    return decisions


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """True only when every decision is ``allow``."""
    return all(d.decision == ALLOW for d in decisions)

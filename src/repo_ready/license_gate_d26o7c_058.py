"""SPDX license expression evaluator and repository dependency license gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a small
AST.  Operator precedence follows SPDX: ``WITH`` binds tightest, then ``AND``,
then ``OR``.  Malformed input and unknown operators raise
:class:`SpdxSyntaxError` (fail-closed); nothing is guessed.

:func:`evaluate_components` applies a :class:`LicensePolicy` to a component
inventory.  Each component is a mapping with a non-empty string ``name`` and a
non-empty string ``license`` (an SPDX expression).  Every component receives a
:class:`ComponentDecision` whose ``status`` is one of :data:`STATUSES`:

- ``"denied"``: the expression's licenses cannot be satisfied without using a
  denylisted license, or the expression names no allowed license at all.
- ``"review"``: the component is acceptable only after a copyleft review
  (a copyleft license is needed to satisfy the expression).
- ``"allowed"``: the expression is satisfiable using allowlisted licenses only.

Evaluation of an expression against a policy is a boolean question per
license: a license is *permitted* when it is on the allowlist and not on the
denylist.  ``AND`` needs both sides, ``OR`` needs either side, and a ``WITH``
clause is judged by its base license.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "REVIEW",
    "STATUSES",
    "ComponentDecision",
    "LicensePolicy",
    "SpdxSyntaxError",
    "evaluate_components",
    "evaluate_expression",
    "license_ids",
    "parse_expression",
]

ALLOWED = "allowed"
REVIEW = "review"
DENIED = "denied"
STATUSES: tuple[str, ...] = (ALLOWED, REVIEW, DENIED)

# Licenses treated as copyleft for review purposes (SPDX identifiers, prefix match).
_COPYLEFT_PREFIXES: tuple[str, ...] = ("GPL-", "LGPL-", "AGPL-", "MPL-", "EPL-", "CDDL-", "EUPL-")

_TOKEN_RE = re.compile(
    r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.+\-]*(?::[A-Za-z0-9.+\-]+)?))"
)
_OPERATORS = ("AND", "OR", "WITH")
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+\-]*(?::[A-Za-z0-9.+\-]+)?$")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally qualified by an exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class BinaryOp:
    """``AND`` or ``OR`` over two sub-expressions."""

    operator: str
    left: "Node"
    right: "Node"


Node = Union[LicenseRef, BinaryOp]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(f"unexpected character {stripped[pos:].lstrip()[:1]!r} at offset {pos}")
        pos = match.end()
        if match.group(1):
            tokens.append(("LPAREN", "("))
        elif match.group(2):
            tokens.append(("RPAREN", ")"))
        else:
            word = match.group(3)
            if word in _OPERATORS:
                tokens.append(("OP", word))
            elif word.upper() in _OPERATORS:
                # SPDX operators are case-sensitive; lowercase forms are unknown.
                raise SpdxSyntaxError(f"unknown operator {word!r}: SPDX operators must be upper case")
            else:
                tokens.append(("ID", word))
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar::

        expr    := and_expr ( "OR" and_expr )*
        and_expr := with_expr ( "AND" with_expr )*
        with_expr := atom ( "WITH" ID )?
        atom    := ID | "(" expr ")"
    """

    def __init__(self, tokens: list[tuple[str, str]], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover[1]!r} in {self._text!r}")
        return node

    def _expr(self) -> Node:
        node = self._and()
        while self._peek() == ("OP", "OR"):
            self._next()
            node = BinaryOp("OR", node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek() == ("OP", "AND"):
            self._next()
            node = BinaryOp("AND", node, self._with())
        return node

    def _with(self) -> Node:
        node = self._atom()
        if self._peek() == ("OP", "WITH"):
            self._next()
            token = self._next()
            if token[0] != "ID":
                raise SpdxSyntaxError(f"WITH must be followed by an exception id in {self._text!r}")
            if not isinstance(node, LicenseRef) or node.exception is not None:
                raise SpdxSyntaxError(f"WITH applies only to a single license id in {self._text!r}")
            node = LicenseRef(node.license_id, token[1])
        return node

    def _atom(self) -> Node:
        token = self._next()
        if token[0] == "LPAREN":
            node = self._expr()
            closing = self._next()
            if closing[0] != "RPAREN":
                raise SpdxSyntaxError(f"expected ')' but found {closing[1]!r} in {self._text!r}")
            return node
        if token[0] == "ID":
            return LicenseRef(token[1])
        raise SpdxSyntaxError(f"unexpected token {token[1]!r} in {self._text!r}")


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: For non-string, empty, malformed or unknown-operator input.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text.strip())
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, text.strip()).parse()


def license_ids(node: Node) -> list[str]:
    """Return every base license id in ``node``, left to right, duplicates kept."""
    if isinstance(node, LicenseRef):
        return [node.license_id]
    return license_ids(node.left) + license_ids(node.right)


def _is_copyleft(license_id: str) -> bool:
    upper = license_id.upper()
    return any(upper.startswith(prefix) for prefix in _COPYLEFT_PREFIXES)


def _satisfied(node: Node, permitted: Callable[[str], bool]) -> bool:
    """Return whether ``node`` can be satisfied when ``permitted`` decides each license."""
    if isinstance(node, LicenseRef):
        return permitted(node.license_id)
    if node.operator == "AND":
        return _satisfied(node.left, permitted) and _satisfied(node.right, permitted)
    return _satisfied(node.left, permitted) or _satisfied(node.right, permitted)


def _clean_ids(value: object, name: str) -> frozenset[str]:
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of license ids, got {type(value).__name__}")
    ids: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
        ids.add(item.strip())
    return frozenset(ids)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist and denylist of SPDX license ids.

    A license is *permitted* when it is on ``allowlist`` and not on ``denylist``.
    Copyleft licenses (GPL, LGPL, AGPL, MPL, EPL, CDDL, EUPL families) are
    permitted only through a copyleft review, which makes the component
    ``"review"`` rather than ``"allowed"``.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _clean_ids(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _clean_ids(self.denylist, "denylist"))
        overlap = sorted(self.allowlist & self.denylist)
        if overlap:
            raise ValueError(f"license ids on both allowlist and denylist: {', '.join(overlap)}")

    def permits(self, license_id: str, *, allow_copyleft: bool) -> bool:
        """Return whether ``license_id`` may be used under this policy."""
        if license_id in self.denylist or license_id not in self.allowlist:
            return False
        return allow_copyleft or not _is_copyleft(license_id)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``status`` is one of :data:`STATUSES`; ``licenses`` lists the base license
    ids named by the expression, in order of appearance.
    """

    name: str
    expression: str
    status: str
    licenses: tuple[str, ...]
    message: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["licenses"] = list(self.licenses)  # JSON-friendly list
        return data


def evaluate_expression(expression: object, policy: LicensePolicy) -> str:
    """Return the policy status (:data:`ALLOWED`, :data:`REVIEW` or :data:`DENIED`)."""
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    node = parse_expression(expression)
    if _satisfied(node, lambda lid: policy.permits(lid, allow_copyleft=False)):
        return ALLOWED
    if _satisfied(node, lambda lid: policy.permits(lid, allow_copyleft=True)):
        return REVIEW
    return DENIED


def _component_fields(component: object, index: int) -> tuple[str, str]:
    field_name = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise SpdxSyntaxError(f"{field_name} must be a mapping")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SpdxSyntaxError(f"{field_name}.name must be a non-empty string")
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        raise SpdxSyntaxError(f"{field_name}.license must be a non-empty string")
    return name.strip(), expression.strip()


def evaluate_components(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is
            not a :class:`LicensePolicy`.
        SpdxSyntaxError: When a component is malformed or its license
            expression cannot be parsed (fail-closed; nothing is guessed).
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, expression = _component_fields(component, index)
        try:
            node = parse_expression(expression)
        except SpdxSyntaxError as error:
            raise SpdxSyntaxError(f"components[{index}] ({name}): {error}") from error
        status = evaluate_expression(expression, policy)
        messages = {
            ALLOWED: "satisfiable with allowlisted licenses",
            REVIEW: "requires copyleft review",
            DENIED: "no permitted way to satisfy the expression",
        }
        decisions.append(
            ComponentDecision(
                name=name,
                expression=expression,
                status=status,
                licenses=tuple(license_ids(node)),
                message=messages[status],
            )
        )
    return decisions

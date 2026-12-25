"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` parses an SPDX license expression with a
  recursive-descent parser.  Grammar, lowest precedence first::

      expression := and_expr ( "OR" and_expr )*
      and_expr   := with_expr ( "AND" with_expr )*
      with_expr  := primary ( "WITH" exception_id )?
      primary    := license_id | "(" expression ")"

  ``license_id`` may carry a trailing ``+`` (or-later).  Operators are
  upper-case keywords as in the SPDX specification.  Malformed expressions,
  empty expressions and unknown operators (for example ``xor`` or lower-case
  ``and``) raise :class:`SpdxExpressionError`; nothing is guessed.

- :func:`evaluate_expression` decides whether an expression is satisfied under
  a leaf predicate.

- :func:`evaluate_inventory` applies a :class:`LicensePolicy` (allowlist,
  denylist and copyleft-review set) to a component inventory.  Every
  component gets one :class:`ComponentDecision` whose ``decision`` is one of
  :data:`PASS`, :data:`REVIEW`, :data:`DENY` or :data:`INVALID`.  A component
  whose expression cannot be parsed is ``INVALID`` (fail-closed).

Matching is case-insensitive.  A ``WITH`` term matches policy entries by its
base license id or by the full ``"<id> WITH <exception>"`` text.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "COPYLEFT_LICENSES",
    "DENY",
    "INVALID",
    "PASS",
    "REVIEW",
    "SpdxExpressionError",
    "And",
    "ComponentDecision",
    "License",
    "LicensePolicy",
    "Node",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Per-component decisions, in increasing severity order.
PASS = "pass"
REVIEW = "review"
DENY = "deny"
INVALID = "invalid"

#: Default copyleft licenses that require human review.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-1.0",
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-1.0",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.0",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
    }
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:"
)


class SpdxExpressionError(ValueError):
    """Raised for empty, malformed or unknown-operator SPDX expressions."""


@dataclass(frozen=True)
class License:
    """A license leaf: ``license_id`` with optional ``+`` and ``WITH`` exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    @property
    def term(self) -> str:
        """Text of this leaf as written, e.g. ``GPL-2.0+ WITH Classpath-exception-2.0``."""
        text = self.license_id + ("+" if self.or_later else "")
        if self.exception is not None:
            text += f" WITH {self.exception}"
        return text


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "ID", "OP"
    value: str
    plus: bool = False


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "()":
            tokens.append(_Token(char, char))
            index += 1
        elif char in _ID_CHARS:
            start = index
            while index < len(text) and text[index] in _ID_CHARS:
                index += 1
            word = text[start:index]
            plus = index < len(text) and text[index] == "+"
            if plus:
                index += 1
            if word in _OPERATORS:
                tokens.append(_Token("OP", word))
            elif word.upper() in _OPERATORS:
                raise SpdxExpressionError(f"unknown operator {word!r} at position {start}")
            else:
                tokens.append(_Token("ID", word, plus))
        else:
            raise SpdxExpressionError(f"unexpected character {char!r} at position {index}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise SpdxExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _at_operator(self, keyword: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "OP" and token.value == keyword

    def parse(self) -> Node:
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxExpressionError(f"unexpected token {leftover.value!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._at_operator("OR"):
            self._pos += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._at_operator("AND"):
            self._pos += 1
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        node = self._primary()
        if not self._at_operator("WITH"):
            return node
        self._pos += 1
        if not isinstance(node, License):
            raise SpdxExpressionError("WITH must follow a license id, not a parenthesised expression")
        token = self._next()
        if token.kind != "ID" or token.plus:
            raise SpdxExpressionError(f"expected exception id after WITH, got {token.value!r}")
        return License(node.license_id, node.or_later, token.value)

    def _primary(self) -> Node:
        token = self._next()
        if token.kind == "(":
            node = self._expression()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise SpdxExpressionError("missing closing parenthesis")
            self._pos += 1
            return node
        if token.kind == "ID":
            return License(token.value, token.plus)
        raise SpdxExpressionError(f"expected license id or '(', got {token.value!r}")


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into a tree of :class:`License`, :class:`And`, :class:`Or`.

    Raises:
        SpdxExpressionError: For non-string, empty, malformed or unknown-operator input.
    """
    if not isinstance(text, str):
        raise SpdxExpressionError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxExpressionError("expression is empty")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(node: Node, leaf: Callable[[License], bool]) -> bool:
    """Return whether ``node`` is satisfied when each license leaf evaluates to ``leaf(License)``.

    ``And`` needs both sides, ``Or`` needs one side.
    """
    if isinstance(node, And):
        return evaluate_expression(node.left, leaf) and evaluate_expression(node.right, leaf)
    if isinstance(node, Or):
        return evaluate_expression(node.left, leaf) or evaluate_expression(node.right, leaf)
    return bool(leaf(node))


_SEVERITY = {PASS: 0, REVIEW: 1, DENY: 2}


def _normalise_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a collection of strings")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {value!r}")
        result.add(value.strip().lower())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Policy sets; matching is case-insensitive.

    - ``allowlist``: when non-empty, licenses outside it are denied.
    - ``denylist``: licenses that are always denied.
    - ``review``: copyleft licenses that need human review (defaults to
      :data:`COPYLEFT_LICENSES`).

    Entries may be bare ids (``"MIT"``) or ``WITH`` terms (``"GPL-2.0 WITH
    Classpath-exception-2.0"``).  Blank entries raise :class:`ValueError`.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    review: frozenset[str] = COPYLEFT_LICENSES

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalise_set(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _normalise_set(self.denylist, "denylist"))
        object.__setattr__(self, "review", _normalise_set(self.review, "review"))


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component: ``decision`` is PASS, REVIEW, DENY or INVALID."""

    name: str
    expression: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reason": self.reason,
        }


def _leaf_verdict(lic: License, policy: LicensePolicy) -> tuple[str, str]:
    """Classify one license leaf; returns (severity, reason)."""
    names = {lic.license_id.lower(), lic.term.lower()}
    if lic.or_later:
        names.add(lic.license_id.lower() + "+")
    if names & policy.denylist:
        return DENY, f"{lic.term} is on the denylist"
    if policy.allowlist and not (names & policy.allowlist):
        return DENY, f"{lic.term} is not on the allowlist"
    if names & policy.review:
        return REVIEW, f"{lic.term} requires copyleft review"
    return PASS, f"{lic.term} is permitted"


def _verdict(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Combine leaf verdicts: AND takes the most severe side, OR the least severe."""
    if isinstance(node, License):
        return _leaf_verdict(node, policy)
    left = _verdict(node.left, policy)
    right = _verdict(node.right, policy)
    if isinstance(node, And):
        return left if _SEVERITY[left[0]] >= _SEVERITY[right[0]] else right
    return left if _SEVERITY[left[0]] <= _SEVERITY[right[0]] else right


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Decide every component of ``components`` against ``policy``, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` SPDX expression.  A component that is malformed or whose
    expression does not parse is ``INVALID`` (fail-closed).

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is not a LicensePolicy.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(ComponentDecision(f"components[{index}]", "", INVALID, "component must be a mapping"))
            continue
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            decisions.append(ComponentDecision(f"components[{index}]", "", INVALID, "name must be a non-empty string"))
            continue
        if not isinstance(expression, str):
            decisions.append(ComponentDecision(name, "", INVALID, "license must be an SPDX expression string"))
            continue
        try:
            node = parse_expression(expression)
        except SpdxExpressionError as error:
            decisions.append(ComponentDecision(name, expression, INVALID, str(error)))
            continue
        severity, reason = _verdict(node, policy)
        decisions.append(ComponentDecision(name, expression, severity, reason))
    return decisions

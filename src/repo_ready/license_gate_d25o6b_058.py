"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser. Grammar (AND binds
tighter than OR, WITH binds to a single license identifier)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license ( "WITH" exception-id )? | "(" expression ")"
    license    := license-id ( "+" )?

Malformed input and unknown operators fail closed with ``SpdxSyntaxError``
(or its subclass ``UnknownOperatorError``). Only the Python standard library is
used and no network access is performed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ERROR",
    "And",
    "Or",
    "LicenseRef",
    "SpdxSyntaxError",
    "UnknownOperatorError",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
ERROR = "error"

DEFAULT_COPYLEFT: frozenset[str] = frozenset(
    {"agpl-3.0", "gpl-2.0", "gpl-3.0", "lgpl-2.1", "lgpl-3.0"}
)

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*")


class SpdxSyntaxError(ValueError):
    """Raised when an SPDX license expression is malformed."""


class UnknownOperatorError(SpdxSyntaxError):
    """Raised when an unknown operator appears where an operator is expected."""


@dataclass(frozen=True)
class LicenseRef:
    """A license identifier, optionally qualified by a WITH exception."""

    license_id: str
    exception: Union[str, None] = None


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[LicenseRef, And, Or]


def _tokenize(text: str) -> list[tuple[str, str]]:
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise SpdxSyntaxError("expression too long")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char in "()":
            tokens.append((char, char))
            pos += 1
        else:
            match = _ID_RE.match(text, pos)
            if match is None:
                raise SpdxSyntaxError(
                    f"unexpected character {char!r} at position {pos}"
                )
            word = match.group(0)
            if word.upper() in _OPERATORS:
                if word not in _OPERATORS:
                    raise SpdxSyntaxError(
                        f"operator {word!r} must be uppercase"
                    )
                tokens.append((word, word))
            else:
                tokens.append(("ID", word))
            pos = match.end()
    tokens.append(("END", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._index = 0
        self._depth = 0

    def _peek(self) -> str:
        return self._tokens[self._index][0]

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def parse(self) -> Node:
        node = self._or()
        kind, value = self._tokens[self._index]
        if kind == "ID":
            raise UnknownOperatorError(f"unknown operator or token {value!r}")
        if kind != "END":
            raise SpdxSyntaxError(f"unexpected token {value!r}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        kind, value = self._advance()
        if kind == "(":
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise SpdxSyntaxError("expression nested too deeply")
            node = self._or()
            if self._peek() != ")":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            self._depth -= 1
            if self._peek() == "WITH":
                raise SpdxSyntaxError("WITH must follow a license identifier")
            return node
        if kind != "ID":
            raise SpdxSyntaxError(f"expected license identifier, got {value!r}")
        if self._peek() == "WITH":
            self._advance()
            if self._peek() != "ID":
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            return LicenseRef(value, self._advance()[1])
        return LicenseRef(value)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises ``SpdxSyntaxError`` (or ``UnknownOperatorError``) on malformed input
    and ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("license expression must be a string")
    if not text.strip():
        raise SpdxSyntaxError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(
    expression: Union[str, Node],
    predicate: Callable[[LicenseRef], bool],
) -> bool:
    """Evaluate an expression, asking ``predicate`` whether each license is OK."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, predicate)


def _evaluate(node: Node, predicate: Callable[[LicenseRef], bool]) -> bool:
    if isinstance(node, And):
        return _evaluate(node.left, predicate) and _evaluate(node.right, predicate)
    if isinstance(node, Or):
        return _evaluate(node.left, predicate) or _evaluate(node.right, predicate)
    return bool(predicate(node))


def _leaves(node: Node) -> list[LicenseRef]:
    if isinstance(node, LicenseRef):
        return [node]
    return _leaves(node.left) + _leaves(node.right)


def _key(license_id: str) -> str:
    """Normalize an identifier for policy matching ("GPL-2.0+" -> "gpl-2.0")."""
    return license_id.rstrip("+").lower()


@dataclass
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX identifiers.

    An empty allowlist means every identifier that is not denied is acceptable.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = field(default_factory=lambda: DEFAULT_COPYLEFT)

    def __post_init__(self) -> None:
        self.allowlist = frozenset(_key(item) for item in self.allowlist)
        self.denylist = frozenset(_key(item) for item in self.denylist)
        self.copyleft = frozenset(_key(item) for item in self.copyleft)

    def is_acceptable(self, ref: LicenseRef) -> bool:
        key = _key(ref.license_id)
        if key in self.denylist:
            return False
        return not self.allowlist or key in self.allowlist

    def is_copyleft(self, ref: LicenseRef) -> bool:
        return _key(ref.license_id) in self.copyleft


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: object
    decision: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if not item.passed)


def evaluate_component(
    name: str, expression: object, policy: LicensePolicy
) -> ComponentDecision:
    """Decide whether one component's license expression passes the policy.

    Decisions: ``allow`` (passes), ``deny`` (denied or not allowlisted),
    ``review`` (only satisfiable through a copyleft license) and ``error``
    (missing or malformed expression). Only ``allow`` passes.
    """
    if not isinstance(expression, str):
        return ComponentDecision(name, expression, ERROR, "missing license expression")
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as exc:
        return ComponentDecision(name, expression, ERROR, f"malformed expression: {exc}")

    if not _evaluate(node, policy.is_acceptable):
        denied = [ref for ref in _leaves(node) if _key(ref.license_id) in policy.denylist]
        if denied:
            reason = f"denied license: {denied[0].license_id}"
        else:
            reason = "license not on allowlist"
        return ComponentDecision(name, expression, DENY, reason)

    if not _evaluate(
        node, lambda ref: policy.is_acceptable(ref) and not policy.is_copyleft(ref)
    ):
        return ComponentDecision(
            name, expression, REVIEW, "copyleft license requires review"
        )

    return ComponentDecision(name, expression, ALLOW, "license acceptable")


def evaluate_inventory(
    components: Mapping[str, object], policy: LicensePolicy
) -> GateResult:
    """Evaluate every ``name -> license expression`` pair against the policy."""
    if not isinstance(components, Mapping):
        raise TypeError("components must be a mapping of name to license expression")
    decisions = tuple(
        evaluate_component(name, expression, policy)
        for name, expression in components.items()
    )
    return GateResult(decisions)

"""SPDX license expression evaluator and repository dependency license policy gate.

Pure standard library.

:func:`parseExpression` turns an SPDX license expression into a tree built
from :class:`LicenseRef`, :class:`WithException`, :class:`AndExpr` and
:class:`OrExpr` nodes using a recursive-descent parser.  Operator precedence is
``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses group.
Operators are matched case-insensitively, as SPDX allows.  Any malformed
expression, unknown operator or unbalanced parenthesis raises
:class:`SpdxSyntaxError` (fail-closed).

:func:`evaluateExpression` decides whether an expression is satisfied by a set
of licenses the project accepts.  ``OR`` is satisfied when either side is,
``AND`` needs both, and a ``WITH`` term is satisfied when its license is
allowed.

:func:`evaluateInventory` applies a :class:`LicensePolicy` to a component
inventory.  Each component is a mapping with a non-empty string ``name`` and a
non-empty string ``license`` expression.  Every component gets one
:class:`ComponentDecision` with a ``status`` of :data:`ALLOWED`,
:data:`DENIED`, :data:`REVIEW` or :data:`INVALID`.  Decision rules, in order:

1. An invalid expression yields ``INVALID`` (never silently allowed).
2. A component whose expression is denied by the denylist yields ``DENIED``.
3. A component whose license terms include a copyleft license yields
   ``REVIEW`` unless the expression is satisfied by the allowlist.
4. A component satisfied by the allowlist yields ``ALLOWED``.
5. Anything else yields ``DENIED`` (not on the allowlist).

:func:`evaluateInventory` raises :class:`TypeError` when its inputs have the
wrong shape.  The gate passes when :attr:`InventoryResult.passed` is true,
which requires every decision to be ``ALLOWED``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOWED",
    "COPYLEFT_LICENSES",
    "DENIED",
    "INVALID",
    "REVIEW",
    "AndExpr",
    "ComponentDecision",
    "InventoryResult",
    "LicensePolicy",
    "LicenseRef",
    "OrExpr",
    "SpdxSyntaxError",
    "WithException",
    "evaluateExpression",
    "evaluateInventory",
    "parseExpression",
]

#: Per-component decision statuses.
ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"
INVALID = "invalid"

#: Well-known copyleft license identifiers that need human review.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "EUPL-1.2",
        "MPL-2.0",
        "CDDL-1.0",
        "EPL-2.0",
    }
)

_OPERATORS = ("AND", "OR", "WITH")


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


# ---------------------------------------------------------------------------
# Expression tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, such as ``MIT``."""

    license_id: str


@dataclass(frozen=True)
class WithException:
    """A license qualified by an exception, ``<license> WITH <exception>``."""

    license_id: str
    exception: str


@dataclass(frozen=True)
class AndExpr:
    """Conjunction: both operands apply."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrExpr:
    """Disjunction: either operand may be chosen."""

    left: "Node"
    right: "Node"


Node = Union[LicenseRef, WithException, AndExpr, OrExpr]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into identifiers, operators and parentheses."""
    tokens: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            tokens.append("".join(current))
            current.clear()

    for char in text:
        if char in "()":
            flush()
            tokens.append(char)
        elif char.isspace():
            flush()
        else:
            current.append(char)
    flush()
    return tokens


class _Parser:
    """Grammar (SPDX operator precedence, WITH tightest):

    expr    := and_expr ( "OR" and_expr )*
    and_expr := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" exception )?
    primary := license-id | "(" expr ")"
    """

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SpdxSyntaxError:
        return SpdxSyntaxError(f"{message} in expression {self._text!r}")

    def parse(self) -> Node:
        node = self._expr()
        if self._peek() is not None:
            raise self._fail(f"unexpected token {self._peek()!r}")
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._is_operator("OR"):
            self._advance()
            node = OrExpr(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._is_operator("AND"):
            self._advance()
            node = AndExpr(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        if self._peek() == "(":
            self._advance()
            node = self._expr()
            if self._peek() != ")":
                raise self._fail("missing closing parenthesis")
            self._advance()
            if self._is_operator("WITH"):
                raise self._fail("WITH must follow a license identifier, not a parenthesised group")
            return node
        license_id = self._identifier("license identifier")
        if self._is_operator("WITH"):
            self._advance()
            exception = self._identifier("exception identifier")
            return WithException(license_id, exception)
        return LicenseRef(license_id)

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise self._fail(f"expected {what} but reached end of expression")
        if token in ("(", ")"):
            raise self._fail(f"expected {what} but found {token!r}")
        if token.upper() in _OPERATORS:
            raise self._fail(f"expected {what} but found operator {token!r}")
        self._advance()
        return token

    def _is_operator(self, name: str) -> bool:
        token = self._peek()
        return token is not None and token.upper() == name


def parseExpression(text: object) -> Node:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        TypeError: When ``text`` is not a string.
        SpdxSyntaxError: When the expression is empty, malformed, contains an
            unknown operator or has unbalanced parentheses.
    """
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    for token in tokens:
        # Unknown operator words such as "XOR" are not identifiers, so they
        # fail here with a clear message instead of being read as licenses.
        if token not in ("(", ")") and not _is_operator_word(token) and not _is_identifier(token):
            raise SpdxSyntaxError(f"invalid license identifier {token!r} in expression {text!r}")
    return _Parser(tokens, text).parse()


def _is_operator_word(token: str) -> bool:
    return token.upper() in _OPERATORS


def _is_identifier(token: str) -> bool:
    """SPDX idstrings: letters, digits, ``.``, ``-`` and ``+`` only."""
    return all(char.isalnum() or char in ".-+" for char in token) and any(
        char.isalnum() for char in token
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _leaf_ids(node: Node) -> Iterable[str]:
    if isinstance(node, LicenseRef):
        yield node.license_id
    elif isinstance(node, WithException):
        yield node.license_id
    else:
        yield from _leaf_ids(node.left)
        yield from _leaf_ids(node.right)


def _satisfied(node: Node, allowed: frozenset[str]) -> bool:
    if isinstance(node, (LicenseRef, WithException)):
        return node.license_id in allowed
    if isinstance(node, AndExpr):
        return _satisfied(node.left, allowed) and _satisfied(node.right, allowed)
    return _satisfied(node.left, allowed) or _satisfied(node.right, allowed)


def evaluateExpression(text: object, allowed: Iterable[str]) -> bool:
    """Return whether the expression ``text`` is satisfied by ``allowed`` licenses.

    ``allowed`` is an iterable of license identifiers.  ``OR`` needs one side
    satisfied, ``AND`` needs both, and a ``WITH`` term is judged by its license.

    Raises:
        TypeError: When ``allowed`` holds a non-string item.
        SpdxSyntaxError: When ``text`` is not a valid expression.
    """
    allowed_set = _as_id_set(allowed, "allowed")
    return _satisfied(parseExpression(text), allowed_set)


def _as_id_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of license identifiers")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} entries must be strings, got {type(value).__name__}")
        result.add(value)
    return frozenset(result)


# ---------------------------------------------------------------------------
# Policy and inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist and denylist of license identifiers.

    ``allowlist`` licenses are accepted; ``denylist`` licenses are always
    rejected, even when the allowlist would also accept them.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _as_id_set(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _as_id_set(self.denylist, "denylist"))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    name: str
    license: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "license": self.license, "status": self.status, "reason": self.reason}


@dataclass(frozen=True)
class InventoryResult:
    """Decisions for a whole inventory, in input order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True when there is at least one component and all are ``ALLOWED``.

        An empty inventory does not pass: there is nothing to certify.
        """
        return bool(self.decisions) and all(d.status == ALLOWED for d in self.decisions)

    def by_status(self, status: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.status == status)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "decisions": [d.to_dict() for d in self.decisions]}


def _decide(name: str, text: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        tree = parseExpression(text)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, text, INVALID, str(error))
    ids = set(_leaf_ids(tree))
    denied = sorted(ids & policy.denylist)
    if denied and _satisfied_by_denylist(tree, policy.denylist):
        return ComponentDecision(name, text, DENIED, f"denied license {denied[0]!r}")
    if _satisfied(tree, policy.allowlist):
        copyleft = sorted(ids & COPYLEFT_LICENSES)
        if copyleft and not _satisfied(tree, policy.allowlist - frozenset(copyleft)):
            return ComponentDecision(name, text, REVIEW, f"copyleft license {copyleft[0]!r} needs review")
        return ComponentDecision(name, text, ALLOWED, "satisfied by allowlist")
    return ComponentDecision(name, text, DENIED, "not satisfied by allowlist")


def _satisfied_by_denylist(tree: Node, denylist: frozenset[str]) -> bool:
    """True when the expression cannot be met without using a denied license.

    An ``OR`` can route around a denied term, so only ``AND`` chains that
    force a denied license count as a denial.
    """
    if isinstance(tree, (LicenseRef, WithException)):
        return tree.license_id in denylist
    if isinstance(tree, AndExpr):
        return _satisfied_by_denylist(tree.left, denylist) or _satisfied_by_denylist(tree.right, denylist)
    return _satisfied_by_denylist(tree.left, denylist) and _satisfied_by_denylist(tree.right, denylist)


def evaluateInventory(components: object, policy: object) -> InventoryResult:
    """Apply ``policy`` to every component and return per-component decisions.

    ``components`` must be a list or tuple of mappings, each with a non-empty
    string ``name`` and a string ``license`` expression.  A malformed component
    entry is reported as an ``INVALID`` decision rather than raising.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy``
            is not a :class:`LicensePolicy`.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError(f"policy must be a LicensePolicy, got {type(policy).__name__}")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(f"components[{index}]", "", INVALID, "component must be a mapping")
            )
            continue
        name = component.get("name")
        text = component.get("license")
        if not isinstance(name, str) or not name.strip():
            decisions.append(ComponentDecision(f"components[{index}]", str(text), INVALID, "name must be a non-empty string"))
            continue
        if not isinstance(text, str):
            decisions.append(ComponentDecision(name, str(text), INVALID, "license must be a string expression"))
            continue
        decisions.append(_decide(name, text, policy))
    return InventoryResult(tuple(decisions))

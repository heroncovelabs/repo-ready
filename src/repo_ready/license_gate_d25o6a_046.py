"""SPDX license expression evaluator and repository dependency license gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a tree using a recursive-descent parser with the standard
precedence (``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses
override).  :func:`evaluate_expression` decides whether such a tree is
satisfied by a set of approved license identifiers.

:func:`evaluate_inventory` applies a policy to a component inventory.  Each
component is a mapping with a non-empty string ``name`` and a non-empty string
``license`` (an SPDX expression).  The policy is a mapping with optional
``allow`` and ``deny`` collections of license identifiers and an optional
``copyleft`` collection of identifiers that require review.  Every component
gets a :class:`ComponentDecision` with one of the :data:`DECISIONS` values.

Malformed or unknown syntax raises :class:`LicenseExpressionError` (fail
closed); nothing is silently accepted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "DECISIONS",
    "LicenseExpressionError",
    "ComponentDecision",
    "LicenseNode",
    "LicenseRef",
    "WithExpr",
    "AndExpr",
    "OrExpr",
    "parse_expression",
    "evaluate_expression",
    "license_identifiers",
    "evaluate_inventory",
]

#: Per-component decisions, in order of severity.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+:]*)")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad policies."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally qualified by ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class WithExpr:
    """A license qualified by an exception: ``<license> WITH <exception>``."""

    license: LicenseRef


@dataclass(frozen=True)
class AndExpr:
    """Conjunction of two or more operands."""

    operands: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class OrExpr:
    """Disjunction of two or more operands."""

    operands: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseRef, AndExpr, OrExpr]


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component: ``decision`` is one of :data:`DECISIONS`."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {stripped[position]!r} at position {position}"
            )
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr -> with_expr -> primary."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> LicenseNode:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise LicenseExpressionError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> LicenseNode:
        # SPDX allows WITH only after a simple identifier, so a parenthesised
        # left operand is rejected here rather than unwrapped by _primary.
        parenthesised = self._peek() == "("
        token = self._primary()
        if self._peek() == "WITH":
            if parenthesised or not isinstance(token, LicenseRef):
                raise LicenseExpressionError("WITH must follow a plain license identifier")
            self._advance()
            exception = self._advance()
            if exception in ("(", ")") or exception in _OPERATORS:
                raise LicenseExpressionError(
                    f"expected exception identifier after WITH, got {exception!r}"
                )
            return WithExpr(LicenseRef(token.identifier, exception))
        return token

    def _primary(self) -> LicenseNode:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise LicenseExpressionError(f"missing closing parenthesis in {self._text!r}")
            self._advance()
            return node
        if token in _OPERATORS or token == ")":
            raise LicenseExpressionError(f"unexpected token {token!r} in {self._text!r}")
        return LicenseRef(token)


def parse_expression(text: object) -> LicenseNode:
    """Parse an SPDX license expression into a tree.

    Raises:
        LicenseExpressionError: For empty input, non-string input, unknown
            characters, unbalanced parentheses, dangling or unknown operators.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise LicenseExpressionError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("expression must not be empty")
    if _has_unknown_operator(tokens):
        raise LicenseExpressionError(f"unknown operator in {text!r}")
    return _Parser(tokens, text).parse()


def _has_unknown_operator(tokens: list[str]) -> bool:
    """Lower-case or mixed-case operators are not SPDX; reject them explicitly."""
    for token in tokens:
        if token.upper() in _OPERATORS and token not in _OPERATORS:
            return True
    return False


def _leaves(node: LicenseNode) -> Iterable[LicenseRef]:
    if isinstance(node, LicenseRef):
        yield node
    elif isinstance(node, WithExpr):
        yield node.license
    else:
        for operand in node.operands:
            yield from _leaves(operand)


def license_identifiers(node: LicenseNode) -> tuple[str, ...]:
    """Return the distinct license identifiers in ``node``, in first-seen order."""
    seen: list[str] = []
    for leaf in _leaves(node):
        if leaf.identifier not in seen:
            seen.append(leaf.identifier)
    return tuple(seen)


def _satisfied(node: LicenseNode, approved: frozenset[str]) -> bool:
    if isinstance(node, LicenseRef):
        return node.identifier in approved
    if isinstance(node, WithExpr):
        return node.license.identifier in approved
    results = (_satisfied(operand, approved) for operand in node.operands)
    return all(results) if isinstance(node, AndExpr) else any(results)


def evaluate_expression(expression: object, approved: Iterable[str]) -> bool:
    """Return True when ``approved`` license identifiers satisfy ``expression``.

    A ``WITH`` term is satisfied by its base license; the exception is
    recorded in the tree but does not change the verdict.  ``AND`` needs all
    operands, ``OR`` needs one.

    Raises:
        LicenseExpressionError: For malformed expressions, or when ``approved``
            is not an iterable of strings.
    """
    node = parse_expression(expression)
    if isinstance(approved, (str, bytes)) or not isinstance(approved, Iterable):
        raise LicenseExpressionError("approved must be an iterable of license identifiers")
    items = list(approved)
    if any(not isinstance(item, str) for item in items):
        raise LicenseExpressionError("approved must contain only strings")
    return _satisfied(node, frozenset(items))


def _string_set(policy: Mapping[str, Any], key: str) -> frozenset[str]:
    value = policy.get(key, ())
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise LicenseExpressionError(f"policy {key!r} must be a collection of strings")
    items = list(value)
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise LicenseExpressionError(f"policy {key!r} must contain only non-empty strings")
    return frozenset(item.strip() for item in items)


def _validate_policy(policy: object) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if not isinstance(policy, Mapping):
        raise LicenseExpressionError("policy must be a mapping")
    unknown = set(policy) - {"allow", "deny", "copyleft"}
    if unknown:
        raise LicenseExpressionError(f"unknown policy keys: {', '.join(sorted(map(str, unknown)))}")
    allow = _string_set(policy, "allow")
    deny = _string_set(policy, "deny")
    copyleft = _string_set(policy, "copyleft")
    overlap = sorted(allow & deny)
    if overlap:
        raise LicenseExpressionError(f"licenses both allowed and denied: {', '.join(overlap)}")
    return allow, deny, copyleft


def _decide(
    expression: str,
    allow: frozenset[str] | None,
    deny: frozenset[str],
    copyleft: frozenset[str],
) -> tuple[str, list[str]]:
    """Return the decision and reasons for one parsed expression.

    Order matters (fail closed): a denied license that leaves no satisfiable
    alternative is DENY; otherwise an allowlist miss or a copyleft-only
    dependency is REVIEW; otherwise ALLOW.  ``allow`` is None when the policy
    has no allowlist, in which case every non-denied license is approved.
    """
    node = parse_expression(expression)
    ids = set(license_identifiers(node))
    usable = frozenset(ids - deny)
    if not _satisfied(node, usable):
        denied = ", ".join(sorted(ids & deny))
        return DENY, [f"denied license: {denied}"]
    approved = usable if allow is None else allow
    if not _satisfied(node, approved):
        return REVIEW, ["license not on allowlist"]
    if ids & copyleft and not _satisfied(node, approved - copyleft):
        found = ", ".join(sorted(ids & copyleft))
        return REVIEW, [f"copyleft license requires review: {found}"]
    return ALLOW, []


def evaluate_inventory(components: object, policy: object) -> list[ComponentDecision]:
    """Decide every component of an inventory against ``policy``.

    ``components`` is a list or tuple of mappings with a non-empty string
    ``name`` and a non-empty string ``license`` (an SPDX expression).
    ``policy`` is a mapping whose optional keys are ``allow`` (when present,
    only these licenses are approved), ``deny`` and ``copyleft`` (licenses
    that need review even when approved).  Results keep input order.

    Raises:
        LicenseExpressionError: For a malformed policy, a malformed component,
            or any license expression that does not parse.
    """
    if not isinstance(components, (list, tuple)):
        raise LicenseExpressionError("components must be a list or tuple")
    allow, deny, copyleft = _validate_policy(policy)
    has_allowlist = isinstance(policy, Mapping) and "allow" in policy
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise LicenseExpressionError(f"components[{index}] must be a mapping")
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            raise LicenseExpressionError(f"components[{index}].name must be a non-empty string")
        if not isinstance(expression, str) or not expression.strip():
            raise LicenseExpressionError(f"components[{index}].license must be a non-empty string")
        decision, reasons = _decide(
            expression, allow if has_allowlist else None, deny, copyleft
        )
        decisions.append(
            ComponentDecision(name.strip(), expression.strip(), decision, tuple(reasons))
        )
    return decisions

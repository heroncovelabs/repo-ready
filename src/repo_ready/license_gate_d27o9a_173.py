"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_spdx` turns an SPDX license expression into an AST using a
  recursive-descent parser.  ``AND`` binds tighter than ``OR``, ``WITH``
  attaches an exception to a single license identifier and parentheses group.
  Malformed input and unknown operators raise :class:`SPDXParseError`.
- :func:`evaluate_spdx` evaluates an AST against a predicate
  ``predicate(license_id, exception) -> bool``.
- :class:`LicensePolicy` holds allowlist, denylist and copyleft-review sets.
- :func:`check_components` gives a per-component :class:`ComponentDecision`;
  :func:`evaluate_inventory` adds an overall :class:`GateResult`.

Matching is case-insensitive.  Anything that cannot be parsed or classified
fails closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "SPDXParseError",
    "License",
    "And",
    "Or",
    "Node",
    "parse_spdx",
    "evaluate_spdx",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "evaluate_component",
    "check_components",
    "evaluate_inventory",
    "PASS",
    "REVIEW",
    "FAIL",
]

PASS = "pass"
REVIEW = "review"
FAIL = "fail"

_MAX_DEPTH = 64
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*)|(.))")


class SPDXParseError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: Optional[str] = None


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SPDXParseError(f"unexpected character at position {pos}")
        lp, rp, ident, bad = match.groups()
        if bad is not None:
            if bad.isspace():
                pos = match.end()
                continue
            raise SPDXParseError(f"unexpected character {bad!r} at position {pos}")
        if lp:
            tokens.append(("LP", lp))
        elif rp:
            tokens.append(("RP", rp))
        elif ident in _OPERATORS:
            tokens.append(("OP", ident))
        elif ident.upper() in _OPERATORS:
            raise SPDXParseError(f"unknown operator {ident!r}")
        else:
            tokens.append(("ID", ident))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[tuple[str, str]]) -> None:
        self._tokens = list(tokens)
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SPDXParseError("unexpected end of expression")
        self._pos += 1
        return token

    def _is_op(self, value: str) -> bool:
        token = self._peek()
        return token is not None and token == ("OP", value)

    def parse(self) -> Node:
        node = self._or(0)
        if self._peek() is not None:
            raise SPDXParseError(f"unexpected token {self._peek()[1]!r}")
        return node

    def _or(self, depth: int) -> Node:
        node = self._and(depth)
        while self._is_op("OR"):
            self._next()
            node = Or(node, self._and(depth))
        return node

    def _and(self, depth: int) -> Node:
        node = self._primary(depth)
        while self._is_op("AND"):
            self._next()
            node = And(node, self._primary(depth))
        return node

    def _primary(self, depth: int) -> Node:
        if depth >= _MAX_DEPTH:
            raise SPDXParseError("expression nested too deeply")
        kind, value = self._next()
        if (kind, value) == ("LP", "("):
            node = self._or(depth + 1)
            if self._next() != ("RP", ")"):
                raise SPDXParseError("expected ')'")
            return node
        if kind != "ID":
            raise SPDXParseError(f"expected license identifier, found {value!r}")
        exception = None
        if self._is_op("WITH"):
            self._next()
            exc_kind, exc_value = self._next()
            if exc_kind != "ID":
                raise SPDXParseError(
                    f"expected exception identifier, found {exc_value!r}"
                )
            exception = exc_value
        return License(value, exception)


def parse_spdx(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXParseError` for empty, malformed or unknown-operator input.
    """
    if not isinstance(text, str):
        raise SPDXParseError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise SPDXParseError("empty license expression")
    return _Parser(tokens).parse()


def evaluate_spdx(
    expression: Union[str, Node],
    predicate: Callable[[str, Optional[str]], bool],
) -> bool:
    """Evaluate an expression: ``AND`` requires both sides, ``OR`` either side."""
    node = parse_spdx(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return bool(predicate(node.id, node.exception))
    if isinstance(node, And):
        return evaluate_spdx(node.left, predicate) and evaluate_spdx(node.right, predicate)
    if isinstance(node, Or):
        return evaluate_spdx(node.left, predicate) or evaluate_spdx(node.right, predicate)
    raise SPDXParseError(f"unknown node type {type(node).__name__}")


def _matches(terms: frozenset, license_id: str, exception: Optional[str]) -> bool:
    if exception and f"{license_id} WITH {exception}".casefold() in terms:
        return True
    return license_id.casefold() in terms


@dataclass(frozen=True)
class LicensePolicy:
    """Policy sets.  ``allowlist=None`` means no allowlist is enforced."""

    allowlist: Optional[frozenset] = None
    denylist: frozenset = field(default_factory=frozenset)
    copyleft: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.allowlist is not None:
            object.__setattr__(self, "allowlist", _normalise(self.allowlist))
        object.__setattr__(self, "denylist", _normalise(self.denylist))
        object.__setattr__(self, "copyleft", _normalise(self.copyleft))


def _normalise(items: Iterable[str]) -> frozenset:
    return frozenset(str(item).strip().casefold() for item in items)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: Optional[str]
    status: str
    reasons: tuple = ()


@dataclass(frozen=True)
class GateResult:
    passed: bool
    decisions: tuple


def evaluate_component(license_expression: Optional[str], policy: LicensePolicy) -> tuple[str, tuple]:
    """Return ``(status, reasons)`` for one license expression.

    ``FAIL`` for missing or malformed expressions, allowlist misses and
    denylisted licenses; ``REVIEW`` when the expression cannot be satisfied
    without a copyleft license; otherwise ``PASS``.
    """
    if not isinstance(license_expression, str) or not license_expression.strip():
        return FAIL, ("missing license",)
    try:
        node = parse_spdx(license_expression)
    except SPDXParseError as exc:
        return FAIL, (f"malformed license expression: {exc}",)

    if policy.allowlist is not None and not evaluate_spdx(
        node, lambda i, e: _matches(policy.allowlist, i, e)
    ):
        return FAIL, ("license not satisfied by allowlist",)
    if not evaluate_spdx(node, lambda i, e: not _matches(policy.denylist, i, e)):
        return FAIL, ("license denied by denylist",)
    if not evaluate_spdx(node, lambda i, e: not _matches(policy.copyleft, i, e)):
        return REVIEW, ("requires copyleft review",)
    return PASS, ()


def check_components(
    components: Iterable[Mapping], policy: LicensePolicy
) -> list[ComponentDecision]:
    """Decide every component of an inventory, keeping input order."""
    decisions = []
    for component in components:
        license_expression = component.get("license")
        status, reasons = evaluate_component(license_expression, policy)
        decisions.append(
            ComponentDecision(
                name=str(component.get("name") or ""),
                version=str(component.get("version") or ""),
                license=license_expression,
                status=status,
                reasons=reasons,
            )
        )
    return decisions


def evaluate_inventory(
    components: Iterable[Mapping],
    policy: LicensePolicy,
    review_blocks: bool = True,
) -> GateResult:
    """Gate an inventory.  Any ``FAIL`` fails the gate; ``REVIEW`` fails it too
    unless ``review_blocks`` is False."""
    decisions = tuple(check_components(components, policy))
    blocking = {FAIL, REVIEW} if review_blocks else {FAIL}
    passed = not any(d.status in blocking for d in decisions)
    return GateResult(passed=passed, decisions=decisions)

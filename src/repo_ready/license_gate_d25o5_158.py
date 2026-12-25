"""Evaluate SPDX license expressions and gate a dependency inventory on policy.

Pure standard library.  Three layers:

- :func:`parse_spdx_expression` parses an SPDX expression with a recursive
  descent parser.  Precedence, loosest first: ``OR``, ``AND``, ``WITH``.
  Parentheses group.  ``WITH`` binds one exception id to a simple license id.
  Operators must be upper case.  Anything malformed, including an unknown
  operator word, raises :class:`SpdxSyntaxError`.
- :class:`LicensePolicy` holds three license-id sets: ``allow``, ``deny`` and
  ``copyleft`` (needs review).  A license id that is in none of them is
  unlisted and fails (fail closed).  Deny beats copyleft, copyleft beats allow.
- :func:`evaluate_inventory` judges each component of an inventory.  ``AND``
  takes the worst of its operands, ``OR`` the best, so one allowed alternative
  is enough for an ``OR``.  A component decision is ``pass``, ``review`` or
  ``fail``; :func:`gate_passes` is true when no component failed.  Components
  with a malformed expression or no license fail with the reason recorded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "FAIL",
    "PASS",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "LicensePolicy",
    "OrNode",
    "SpdxSyntaxError",
    "evaluate_inventory",
    "gate_passes",
    "parse_spdx_expression",
    "spdx_license_ids",
]

#: Component decisions, least to most severe.
PASS = "pass"
REVIEW = "review"
FAIL = "fail"

_RANK = {PASS: 0, REVIEW: 1, FAIL: 2}
_DECISION_BY_RANK = {rank: decision for decision, rank in _RANK.items()}
_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+]*")
_MAX_DEPTH = 64


class SpdxSyntaxError(ValueError):
    """Raised for an SPDX expression that is empty, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseNode:
    """A simple license id, optionally with a ``WITH`` exception id."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    """Two or more operands joined by ``AND``."""

    children: tuple


@dataclass(frozen=True)
class OrNode:
    """Two or more operands joined by ``OR``."""

    children: tuple


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``(kind, value)`` tokens.

    Kinds: ``"ID"``, ``"OP"``, ``"("`` and ``")"``.
    """
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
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
        end = index
        while end < length and not text[end].isspace() and text[end] not in "()":
            end += 1
        word = text[index:end]
        index = end
        if word in _OPERATORS:
            tokens.append(("OP", word))
        elif word.upper() in _OPERATORS:
            raise SpdxSyntaxError(f"operator {word!r} must be upper case")
        elif _ID_RE.fullmatch(word):
            tokens.append(("ID", word))
        else:
            raise SpdxSyntaxError(f"invalid license identifier {word!r}")
    if not tokens:
        raise SpdxSyntaxError("empty license expression")
    return tokens


class _Parser:
    """Recursive-descent parser over the token list from :func:`_tokenize`."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Any:
        node = self._or(0)
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover[1]!r}")
        return node

    def _enter(self, depth: int) -> int:
        if depth > _MAX_DEPTH:
            raise SpdxSyntaxError(f"expression nests deeper than {_MAX_DEPTH} levels")
        return depth + 1

    def _or(self, depth: int) -> Any:
        depth = self._enter(depth)
        children = [self._and(depth)]
        while self._peek() == ("OP", "OR"):
            self._take()
            children.append(self._and(depth))
        return children[0] if len(children) == 1 else OrNode(tuple(children))

    def _and(self, depth: int) -> Any:
        depth = self._enter(depth)
        children = [self._with(depth)]
        while self._peek() == ("OP", "AND"):
            self._take()
            children.append(self._with(depth))
        return children[0] if len(children) == 1 else AndNode(tuple(children))

    def _with(self, depth: int) -> Any:
        node = self._primary(depth)
        if self._peek() == ("OP", "WITH"):
            self._take()
            if not isinstance(node, LicenseNode) or node.exception is not None:
                raise SpdxSyntaxError("WITH must follow a simple license id")
            kind, value = self._take()
            if kind != "ID":
                raise SpdxSyntaxError(f"expected an exception id after WITH, got {value!r}")
            node = LicenseNode(node.identifier, value)
        return node

    def _primary(self, depth: int) -> Any:
        kind, value = self._take()
        if kind == "ID":
            return LicenseNode(value)
        if kind == "(":
            depth = self._enter(depth)
            node = self._or(depth)
            if self._peek() != (")", ")"):
                raise SpdxSyntaxError("missing closing parenthesis")
            self._take()
            return node
        raise SpdxSyntaxError(f"unexpected token {value!r}")


def parse_spdx_expression(text: str) -> LicenseNode | AndNode | OrNode:
    """Parse an SPDX license expression into a tree.

    ``AND`` and ``OR`` nodes hold two or more children; a single license is a
    :class:`LicenseNode`.  ``WITH`` is stored on the license node's
    ``exception``.

    Raises:
        TypeError: When ``text`` is not a string.
        SpdxSyntaxError: When the expression is empty, malformed, or uses an
            unknown or lower-case operator, or nests too deeply.
    """
    return _Parser(_tokenize(text)).parse()


def spdx_license_ids(text: str) -> tuple[str, ...]:
    """Return the license ids named in ``text`` in order, without exceptions.

    Raises the same errors as :func:`parse_spdx_expression`.
    """
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, LicenseNode):
            found.append(node.identifier)
        else:
            for child in node.children:
                walk(child)

    walk(parse_spdx_expression(text))
    return tuple(found)


@dataclass(frozen=True)
class LicensePolicy:
    """License-id sets for the gate.  Matching ignores case.

    ``deny`` wins over ``copyleft``, which wins over ``allow``.  An id in none
    of the sets is unlisted and fails.
    """

    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    copyleft: frozenset = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft"):
            value = getattr(self, name)
            if not isinstance(value, (set, frozenset, list, tuple)):
                raise TypeError(f"{name} must be a set, frozenset, list or tuple")
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
            object.__setattr__(self, name, frozenset(item.strip().lower() for item in value))

    def classify(self, identifier: str) -> str:
        """Return ``pass``, ``review`` or ``fail`` for one license id."""
        key = identifier.lower()
        if key in self.deny:
            return FAIL
        if key in self.copyleft:
            return REVIEW
        if key in self.allow:
            return PASS
        return FAIL


def _decide(node: Any, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseNode):
        return policy.classify(node.identifier)
    ranks = [_RANK[_decide(child, policy)] for child in node.children]
    if isinstance(node, AndNode):
        return _DECISION_BY_RANK[max(ranks)]
    return _DECISION_BY_RANK[min(ranks)]


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict on one inventory component."""

    name: str
    expression: str | None
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _judge(name: str, license_expr: Any, policy: LicensePolicy) -> ComponentDecision:
    if license_expr is None or (isinstance(license_expr, str) and not license_expr.strip()):
        return ComponentDecision(name, None, FAIL, "no license declared")
    if not isinstance(license_expr, str):
        raise ValueError(f"component {name!r} license must be a string or None")
    try:
        tree = parse_spdx_expression(license_expr)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, license_expr, FAIL, f"malformed expression: {error}")
    decision = _decide(tree, policy)
    reasons = {PASS: "allowed", REVIEW: "copyleft license needs review", FAIL: "license not allowed"}
    return ComponentDecision(name, license_expr, decision, reasons[decision])


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Judge each component of ``components`` against ``policy``.

    ``components`` is a list or tuple of mappings with a non-empty string
    ``name`` and a ``license`` that is an SPDX expression string or ``None``.
    Results keep the input order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy``
            is not a :class:`LicensePolicy`.
        ValueError: When a component is not a mapping, has no usable name, or
            its ``license`` is neither a string nor ``None``.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    results: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        results.append(_judge(name.strip(), component.get("license"), policy))
    return results


def gate_passes(decisions: object) -> bool:
    """Return ``True`` when no decision in ``decisions`` is ``fail``.

    Review decisions do not block the gate.  An empty sequence passes.

    Raises:
        TypeError: When ``decisions`` is not a list or tuple of
            :class:`ComponentDecision` objects.
    """
    if not isinstance(decisions, (list, tuple)):
        raise TypeError("decisions must be a list or tuple")
    for item in decisions:
        if not isinstance(item, ComponentDecision):
            raise TypeError("decisions must contain ComponentDecision objects")
    return all(item.decision != FAIL for item in decisions)

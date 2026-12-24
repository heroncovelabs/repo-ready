"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser that supports ``AND``,
``OR``, ``WITH`` exceptions, a ``+`` suffix and nested parentheses. Precedence
is ``WITH`` > ``AND`` > ``OR``. Malformed input raises :class:`SPDXSyntaxError`;
the policy gate treats it as a denial (fail-closed).

Only the Python standard library is used. No network access is performed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "DEFAULT_ALLOWLIST",
    "DEFAULT_COPYLEFT",
    "SPDXSyntaxError",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "LicensePolicy",
    "ComponentDecision",
    "PolicyReport",
    "parse_spdx_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

DEFAULT_ALLOWLIST: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause")

DEFAULT_COPYLEFT: tuple[str, ...] = (
    "GPL-2.0",
    "GPL-3.0",
    "LGPL-2.1",
    "LGPL-3.0",
    "AGPL-3.0",
    "MPL-2.0",
    "EPL-2.0",
    "CDDL-1.0",
)

MAX_NESTING = 64

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}
_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:\-]*\+?")


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseRef, AndNode, OrNode]


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists (case-insensitive)."""

    allowlist: tuple[str, ...] = DEFAULT_ALLOWLIST
    denylist: tuple[str, ...] = ()
    copyleft_review: tuple[str, ...] = DEFAULT_COPYLEFT


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    decision: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (fail-closed)."""
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Return ``(kind, value)`` tokens; kind is ``(``, ``)``, ``ID``, or an operator."""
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
                raise SPDXSyntaxError(f"unexpected character {char!r} at position {pos}")
            word = match.group(0)
            if word.upper() in _OPERATORS:
                if word not in _OPERATORS:
                    raise SPDXSyntaxError(f"unknown operator {word!r}; operators must be uppercase")
                tokens.append((word, word))
            else:
                tokens.append(("ID", word))
            pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _peek_kind(self) -> str | None:
        return self._tokens[self._pos][0] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        if self._pos >= len(self._tokens):
            raise SPDXSyntaxError("unexpected end of expression")
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    @staticmethod
    def _unexpected(token: tuple[str, str]) -> SPDXSyntaxError:
        kind, value = token
        if kind == "ID":
            return SPDXSyntaxError(f"unknown operator {value!r}")
        return SPDXSyntaxError(f"unexpected token {value!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._or()
        if self._pos < len(self._tokens):
            raise self._unexpected(self._tokens[self._pos])
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek_kind() == "OR":
            self._advance()
            node = OrNode(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek_kind() == "AND":
            self._advance()
            node = AndNode(node, self._with())
        return node

    def _with(self) -> Node:
        kind = self._peek_kind()
        if kind == "(":
            self._advance()
            self._depth += 1
            if self._depth > MAX_NESTING:
                raise SPDXSyntaxError(f"expression nested deeper than {MAX_NESTING} levels")
            node = self._or()
            if self._peek_kind() != ")":
                raise SPDXSyntaxError("missing closing parenthesis")
            self._advance()
            self._depth -= 1
            if self._peek_kind() == "WITH":
                raise SPDXSyntaxError("WITH must follow a license identifier, not a parenthesis")
            return node
        if kind == "ID":
            _, license_id = self._advance()
            exception = None
            if self._peek_kind() == "WITH":
                self._advance()
                if self._peek_kind() != "ID":
                    raise SPDXSyntaxError("expected exception identifier after WITH")
                _, exception = self._advance()
            return LicenseRef(license_id, exception)
        if kind is None:
            raise SPDXSyntaxError("unexpected end of expression")
        raise self._unexpected(self._tokens[self._pos])


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input, unknown operators,
    non-string input and empty expressions.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _key_set(ids: Iterable[str]) -> set[str]:
    return {item.strip().lower() for item in ids}


def _base_key(key: str) -> str:
    return key[:-1] if key.endswith("+") else key


def _leaf(node: LicenseRef, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    key = node.license_id.lower()
    base = _base_key(key)
    deny = _key_set(policy.denylist)
    if key in deny or base in deny:
        return DENY, (f"{node.license_id} is denylisted",)
    if node.exception is not None and node.exception.lower() in deny:
        return DENY, (f"exception {node.exception} is denylisted",)
    if base in _key_set(policy.copyleft_review):
        return REVIEW, (f"{node.license_id} is copyleft and requires review",)
    if key in _key_set(policy.allowlist) or base in _key_set(policy.allowlist):
        return ALLOW, ()
    return DENY, (f"{node.license_id} is not in the allowlist",)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseRef):
        return _leaf(node, policy)
    left_d, left_r = _decide(node.left, policy)
    right_d, right_r = _decide(node.right, policy)
    if isinstance(node, AndNode):
        # Every branch must pass: the worst branch decides.
        worst = min(left_d, right_d, key=_RANK.__getitem__)
        return worst, ((left_r + right_r) if worst != ALLOW else ())
    # OR: one passing branch is enough: the best branch decides.
    return max((left_d, left_r), (right_d, right_r), key=lambda r: _RANK[r[0]])


def evaluate_expression(expression: str, policy: LicensePolicy | None = None) -> str:
    """Return ``allow``, ``review`` or ``deny`` for an SPDX expression.

    Raises :class:`SPDXSyntaxError` if the expression is malformed.
    """
    return _decide(parse_spdx_expression(expression), policy or LicensePolicy())[0]


def evaluate_component(
    name: str, expression: str | None, policy: LicensePolicy | None = None
) -> ComponentDecision:
    """Decide one component. Missing or malformed expressions are denied."""
    if expression is None:
        return ComponentDecision(name, None, DENY, ("missing license expression",))
    try:
        node = parse_spdx_expression(expression)
    except SPDXSyntaxError as exc:
        return ComponentDecision(name, expression, DENY, (f"malformed license expression: {exc}",))
    decision, reasons = _decide(node, policy or LicensePolicy())
    return ComponentDecision(name, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy | None = None
) -> PolicyReport:
    """Evaluate ``{"name": ..., "license": ...}`` entries against a policy.

    Each entry gets its own decision. Entries that are not mappings raise
    :class:`TypeError`.
    """
    active = policy or LicensePolicy()
    decisions: list[ComponentDecision] = []
    for item in components:
        if not isinstance(item, Mapping):
            raise TypeError(f"component entry must be a mapping, got {type(item).__name__}")
        name = str(item.get("name", ""))
        expression = item.get("license")
        if expression is not None and not isinstance(expression, str):
            expression = str(expression)
        decisions.append(evaluate_component(name, expression, active))
    return PolicyReport(tuple(decisions))

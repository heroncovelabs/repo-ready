"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

    expression := and-expr ( "OR" and-expr )*
    and-expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
matched in all-upper or all-lower case, as SPDX allows.  Anything else --
an unknown operator such as ``XOR``, a stray character, unbalanced
parentheses, a dangling operator or an empty expression -- raises
:class:`LicenseExpressionError`; nothing malformed is ever evaluated.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is decided on its own:

- ``deny`` when it is on the denylist,
- ``review`` when it is on the copyleft-review list,
- ``allow`` when it is on the allowlist,
- ``deny`` otherwise, so unknown licenses fail closed.

A ``WITH`` term is looked up by its full ``"<license> WITH <exception>"``
form first and falls back to the bare license, so a policy can allow a
specific exception (``GPL-2.0-only WITH Classpath-exception-2.0``) while
denying the plain license.  Identifiers match case-insensitively.  ``OR``
lets the consumer pick the most permissive option and ``AND`` imposes the
most restrictive one, using the order ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component; the gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)")


class LicenseExpressionError(ValueError):
    """Raised for any SPDX expression that cannot be parsed unambiguously."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Operands joined by ``AND``: every license applies."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: the consumer may pick any one."""

    operands: tuple[Node, ...]


Node = Union[License, Conjunction, Disjunction]


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "operator" or "word"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        if match.group("paren"):
            tokens.append(_Token("paren", match.group("paren"), position))
        elif match.group("word"):
            word = match.group("word")
            if word in _OPERATORS or (word.islower() and word.upper() in _OPERATORS):
                tokens.append(_Token("operator", word.upper(), position))
            else:
                tokens.append(_Token("word", word, position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept(self, kind: str, value: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind and token.value == value:
            self._index += 1
            return True
        return False

    def _unexpected(self, token: _Token | None) -> LicenseExpressionError:
        if token is None:
            return LicenseExpressionError("unexpected end of expression")
        if token.kind == "word":
            return LicenseExpressionError(
                f"unknown operator {token.value!r} at position {token.position}"
            )
        return LicenseExpressionError(
            f"unexpected {token.value!r} at position {token.position}"
        )

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._accept("operator", "OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._term()]
        while self._accept("operator", "AND"):
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _term(self) -> Node:
        if self._accept("paren", "("):
            node = self._expression()
            if not self._accept("paren", ")"):
                token = self._peek()
                if token is None:
                    raise LicenseExpressionError("missing closing parenthesis")
                raise self._unexpected(token)
            return node
        identifier = self._word()
        exception = self._word() if self._accept("operator", "WITH") else None
        return License(identifier, exception)

    def _word(self) -> str:
        token = self._peek()
        if token is None or token.kind != "word":
            raise self._unexpected(token)
        self._index += 1
        return token.value


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising on any malformed input."""
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


def _normalise(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; any term on none of them is denied."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalise(self.allowlist))
        object.__setattr__(self, "denylist", _normalise(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalise(self.copyleft_review))

    def decide_license(self, license: License) -> str:
        """Decide a single license term, preferring its full ``WITH`` form."""
        keys = [license.identifier.casefold()]
        if license.exception is not None:
            keys.insert(0, str(license).casefold())
        for key in keys:
            if key in self.denylist:
                return DENY
            if key in self.copyleft_review:
                return REVIEW
            if key in self.allowlist:
                return ALLOW
        return DENY


def _combine(node: Node, decide: Callable[[License], str]) -> str:
    if isinstance(node, License):
        return decide(node)
    decisions = [_combine(operand, decide) for operand in node.operands]
    pick = min if isinstance(node, Disjunction) else max
    return pick(decisions, key=_SEVERITY.__getitem__)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> str:
    """Return ``allow``, ``review`` or ``deny`` for an expression under ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _combine(node, policy.decide_license)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are allowed."""

    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(component.decision == ALLOW for component in self.components)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == decision)


_REASONS = {
    ALLOW: "license expression satisfies the allowlist",
    REVIEW: "copyleft license requires review",
    DENY: "license is denylisted or not allowlisted",
}


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    try:
        decision = evaluate_expression(parse_expression(expression), policy)
    except LicenseExpressionError as error:
        reason = f"invalid license expression: {error}"
        return ComponentDecision(name, version, str(expression), DENY, reason)
    return ComponentDecision(name, version, expression, decision, _REASONS[decision])


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name", "version", "license"}`` component under ``policy``.

    Components with a missing or malformed license expression are denied.
    """
    return GateReport(tuple(_decide_component(component, policy) for component in components))

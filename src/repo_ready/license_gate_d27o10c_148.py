"""Evaluate SPDX license expressions and gate component inventories by policy.

The expression parser is a small recursive-descent parser implementing the SPDX
grammar: ``AND`` binds tighter than ``OR``, ``WITH`` attaches an exception to a
simple license identifier, and parentheses group sub-expressions. Anything that
does not match the grammar (including unknown operators) raises
:class:`SPDXExpressionError`; the policy gate treats such components as denied
(fail-closed).

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "DEFAULT_COPYLEFT_PREFIXES",
    "MAX_NESTING_DEPTH",
    "SPDXExpressionError",
    "Term",
    "And",
    "Or",
    "Node",
    "parse_expression",
    "evaluate",
    "evaluate_expression",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "evaluate_component",
    "evaluate_inventory",
    "inventory_passes",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

DEFAULT_COPYLEFT_PREFIXES: tuple[str, ...] = (
    "gpl-",
    "lgpl-",
    "agpl-",
    "mpl-",
    "epl-",
    "cddl-",
    "eupl-",
)

MAX_NESTING_DEPTH = 64

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<lparen>\()|(?P<rparen>\))"
    r"|(?P<word>[A-Za-z0-9][A-Za-z0-9.+:\-]*)|(?P<bad>\S))"
)


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class Term:
    """A simple license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    @property
    def base_id(self) -> str:
        return self.license_id.casefold()

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[Term, And, Or]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup or ""
        value = match.group(kind)
        if kind == "bad":
            raise SPDXExpressionError(
                f"unknown operator or invalid character {value!r} in {text!r}"
            )
        if kind == "word":
            if value in _OPERATORS:
                kind = value
            else:
                kind = "ident"
        tokens.append((kind, value))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> str | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos][0]
        return None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SPDXExpressionError:
        return SPDXExpressionError(f"{message} in {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._fail("empty license expression")
        node = self._parse_or()
        if self._pos < len(self._tokens):
            _, value = self._tokens[self._pos]
            if value.isupper() and value.isalpha():
                raise self._fail(f"unknown operator {value!r}")
            raise self._fail(f"unexpected token {value!r}")
        return node

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_primary()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._parse_primary())
        return node

    def _parse_primary(self) -> Node:
        kind = self._peek()
        if kind is None:
            raise self._fail("unexpected end of expression")
        if kind == "lparen":
            self._advance()
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise self._fail("expression nested too deeply")
            node = self._parse_or()
            if self._peek() != "rparen":
                raise self._fail("missing closing ')'")
            self._advance()
            self._depth -= 1
            return node
        if kind == "ident":
            _, license_id = self._advance()
            exception = None
            if self._peek() == "WITH":
                self._advance()
                if self._peek() != "ident":
                    raise self._fail("expected exception identifier after WITH")
                _, exception = self._advance()
            return Term(license_id, exception)
        _, value = self._tokens[self._pos]
        raise self._fail(f"unexpected token {value!r}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into a tree of nodes.

    Raises :class:`SPDXExpressionError` for any malformed input.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


def evaluate(node: Node, predicate: Callable[[Term], bool]) -> bool:
    """Evaluate a parsed tree, asking ``predicate`` about each simple term."""
    if isinstance(node, Term):
        return bool(predicate(node))
    if isinstance(node, And):
        return evaluate(node.left, predicate) and evaluate(node.right, predicate)
    return evaluate(node.left, predicate) or evaluate(node.right, predicate)


def evaluate_expression(text: str, predicate: Callable[[Term], bool]) -> bool:
    """Parse ``text`` and evaluate it with ``predicate``."""
    return evaluate(parse_expression(text), predicate)


def _terms(node: Node) -> Iterator[Term]:
    if isinstance(node, Term):
        yield node
    else:
        yield from _terms(node.left)
        yield from _terms(node.right)


def _casefold_set(name: str, values: Iterable[str] | None) -> frozenset[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        raise TypeError(f"{name} must be an iterable of strings, not a single string")
    return frozenset(str(v).casefold() for v in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist / denylist / copyleft-review policy.

    ``allowlist=None`` means no allowlist restriction; an empty allowlist permits
    nothing. Comparisons ignore case and use the license id without exception.
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    copyleft_prefixes: tuple[str, ...] = DEFAULT_COPYLEFT_PREFIXES

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _casefold_set("allowlist", self.allowlist))
        denied = _casefold_set("denylist", self.denylist)
        object.__setattr__(self, "denylist", denied if denied is not None else frozenset())
        object.__setattr__(
            self,
            "copyleft_prefixes",
            tuple(p.casefold() for p in self.copyleft_prefixes),
        )

    def is_permitted(self, term: Term) -> bool:
        if term.base_id in self.denylist:
            return False
        return self.allowlist is None or term.base_id in self.allowlist

    def is_copyleft(self, term: Term) -> bool:
        return term.base_id.startswith(self.copyleft_prefixes)


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: str
    decision: str
    reason: str


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component. Malformed expressions are denied (fail-closed)."""
    expression = component.license_expression

    def decide(decision: str, reason: str) -> ComponentDecision:
        return ComponentDecision(component.name, str(expression), decision, reason)

    try:
        node = parse_expression(expression)
    except SPDXExpressionError as exc:
        return decide(DENY, f"invalid license expression: {exc}")

    if evaluate(node, lambda t: policy.is_permitted(t) and not policy.is_copyleft(t)):
        return decide(ALLOW, "all licenses permitted")
    if evaluate(node, policy.is_permitted):
        return decide(REVIEW, "copyleft license requires review")
    offending = sorted({str(t) for t in _terms(node) if not policy.is_permitted(t)})
    return decide(DENY, "denied by policy: " + ", ".join(offending))


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy
) -> list[ComponentDecision]:
    """Return one decision per component, in input order."""
    return [evaluate_component(c, policy) for c in components]


def inventory_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """True only when every component is allowed (review and deny both fail)."""
    return all(d.decision == ALLOW for d in decisions)

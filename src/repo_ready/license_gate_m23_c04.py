"""Evaluate SPDX license expressions and apply a dependency license policy gate.

A recursive-descent parser turns an SPDX expression into a small tree.
``AND`` binds tighter than ``OR`` and ``WITH`` binds to a single license
identifier. Malformed input and unknown operators raise
``SPDXExpressionError`` (or its subclass ``SPDXUnknownOperatorError``), so the
gate fails closed.

Only the Python standard library is used. No network access is performed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Union

__all__ = [
    "PASS",
    "REVIEW",
    "FAIL",
    "SPDXExpressionError",
    "SPDXUnknownOperatorError",
    "LicenseTerm",
    "Compound",
    "LicensePolicy",
    "ComponentDecision",
    "parse_spdx",
    "evaluate_expression",
    "evaluate_policy",
    "evaluate_inventory",
    "inventory_passes",
]

PASS = "pass"
REVIEW = "review"
FAIL = "fail"

# Copyleft license families (version/"-only"/"-or-later" suffixes are ignored).
COPYLEFT_FAMILIES: frozenset[str] = frozenset(
    {
        "GPL-2.0",
        "GPL-3.0",
        "LGPL-2.0",
        "LGPL-2.1",
        "LGPL-3.0",
        "AGPL-3.0",
        "MPL-2.0",
        "EPL-1.0",
        "EPL-2.0",
        "CDDL-1.0",
        "EUPL-1.2",
    }
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX expressions. The gate fails closed on it."""


class SPDXUnknownOperatorError(SPDXExpressionError):
    """Raised when an operator-like word is not one of AND, OR or WITH."""


@dataclass(frozen=True)
class LicenseTerm:
    """A license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    @property
    def base(self) -> str:
        """The identifier without a trailing ``+`` (or-later marker)."""
        return self.license_id.rstrip("+")

    @property
    def key(self) -> str:
        """Full text of the term, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """An ``AND`` or ``OR`` of two or more sub-expressions."""

    op: str
    children: tuple[Union["LicenseTerm", "Compound"], ...]


Node = Union[LicenseTerm, Compound]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append((ch, ch))
            i += 1
        else:
            match = _WORD_RE.match(text, i)
            if match is None:
                raise SPDXExpressionError(f"unexpected character {ch!r} at offset {i}")
            tokens.append(("WORD", match.group()))
            i = match.end()
    return tokens


def _unexpected(token: tuple[str, str]) -> SPDXExpressionError:
    kind, text = token
    if kind == "WORD" and text not in _OPERATORS and text.isalpha():
        return SPDXUnknownOperatorError(f"unknown operator {text!r}")
    return SPDXExpressionError(f"unexpected token {text!r}")


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _is_word(self, text: str) -> bool:
        token = self._peek()
        return token is not None and token[0] == "WORD" and token[1] == text

    def parse(self) -> Node:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            raise _unexpected(token)
        return node

    def _or_expr(self) -> Node:
        children = [self._and_expr()]
        while self._is_word("OR"):
            self._pos += 1
            children.append(self._and_expr())
        if len(children) == 1:
            return children[0]
        return Compound("OR", tuple(children))

    def _and_expr(self) -> Node:
        children = [self._primary()]
        while self._is_word("AND"):
            self._pos += 1
            children.append(self._primary())
        if len(children) == 1:
            return children[0]
        return Compound("AND", tuple(children))

    def _primary(self) -> Node:
        token = self._peek()
        if token is None:
            raise SPDXExpressionError("unexpected end of expression")
        kind, text = token
        if kind == "(":
            self._pos += 1
            node = self._or_expr()
            closing = self._peek()
            if closing is None:
                raise SPDXExpressionError("missing closing parenthesis")
            if closing[0] != ")":
                raise _unexpected(closing)
            self._pos += 1
            return node
        if kind == ")":
            raise SPDXExpressionError("unexpected ')'")
        if text in _OPERATORS:
            raise SPDXExpressionError(f"operator {text!r} must follow a license identifier")
        self._pos += 1
        exception = None
        if self._is_word("WITH"):
            self._pos += 1
            exc = self._peek()
            if exc is None or exc[0] != "WORD" or exc[1] in _OPERATORS:
                raise SPDXExpressionError("WITH must be followed by an exception identifier")
            self._pos += 1
            exception = exc[1]
        return LicenseTerm(text, exception)


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises SPDXExpressionError for non-strings, empty or malformed input, and
    SPDXUnknownOperatorError for unknown operator words.
    """
    if not isinstance(expression, str):
        raise SPDXExpressionError("expression must be a string")
    tokens = _tokenize(expression)
    if not tokens:
        raise SPDXExpressionError("empty expression")
    return _Parser(tokens).parse()


def _accepts(node: Node, accepted: frozenset[str]) -> bool:
    if isinstance(node, LicenseTerm):
        if node.key in accepted:
            return True
        return node.exception is None and node.license_id in accepted
    results = (_accepts(child, accepted) for child in node.children)
    return all(results) if node.op == "AND" else any(results)


def evaluate_expression(expression: str, accepted: Iterable[str]) -> bool:
    """Return True when the licenses in ``accepted`` satisfy ``expression``.

    ``AND`` needs every operand; ``OR`` needs at least one. A ``WITH`` term is
    accepted by its full key (``"X WITH Y"``) only.
    """
    return _accepts(parse_spdx(expression), frozenset(accepted))


@dataclass(frozen=True)
class LicensePolicy:
    """License policy. ``allowlist=None`` means every license is allowed by default.

    ``denylist`` matches the full term, the identifier, or the base identifier,
    so a denied license stays denied even with a ``WITH`` exception.
    ``copyleft_review`` marks copyleft licenses for manual review.
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    copyleft_review: bool = True

    def __post_init__(self) -> None:
        if self.allowlist is not None:
            object.__setattr__(self, "allowlist", frozenset(self.allowlist))
        object.__setattr__(self, "denylist", frozenset(self.denylist))


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component. ``decision`` is PASS, REVIEW or FAIL."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


def _is_copyleft(base: str) -> bool:
    for suffix in ("-only", "-or-later"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base in COPYLEFT_FAMILIES


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str | None]:
    if {term.key, term.license_id, term.base} & policy.denylist:
        return FAIL, f"denylisted: {term.key}"
    if policy.allowlist is not None:
        allowed = term.key in policy.allowlist or (
            term.exception is None and bool({term.license_id, term.base} & policy.allowlist)
        )
        if not allowed:
            return FAIL, f"not in allowlist: {term.key}"
    if policy.copyleft_review and _is_copyleft(term.base):
        return REVIEW, f"copyleft requires review: {term.key}"
    return PASS, None


def _decide(node: Node, policy: LicensePolicy, reasons: list[str]) -> str:
    if isinstance(node, LicenseTerm):
        decision, reason = _decide_term(node, policy)
        if reason is not None:
            reasons.append(reason)
        return decision
    decisions = [_decide(child, policy, reasons) for child in node.children]
    if node.op == "AND":
        if FAIL in decisions:
            return FAIL
        return REVIEW if REVIEW in decisions else PASS
    # OR: the licensee may choose any alternative, so the best one wins.
    if PASS in decisions:
        return PASS
    return REVIEW if REVIEW in decisions else FAIL


def evaluate_policy(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Apply ``policy`` to one component's license expression."""
    reasons: list[str] = []
    decision = _decide(parse_spdx(expression), policy, reasons)
    return ComponentDecision(name, expression, decision, tuple(reasons))


def evaluate_inventory(
    components: Mapping[str, str], policy: LicensePolicy
) -> tuple[ComponentDecision, ...]:
    """Evaluate ``{component name: SPDX expression}`` in insertion order.

    A malformed expression raises SPDXExpressionError, naming the component.
    """
    decisions = []
    for name, expression in components.items():
        try:
            decisions.append(evaluate_policy(name, expression, policy))
        except SPDXExpressionError as exc:
            raise type(exc)(f"component {name!r}: {exc}") from exc
    return tuple(decisions)


def inventory_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Gate result: True only when every component passes without review."""
    return all(d.decision == PASS for d in decisions)

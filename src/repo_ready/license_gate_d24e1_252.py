"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed by a recursive-descent parser with SPDX precedence:
``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Malformed expressions and unknown operators fail closed with a dedicated
error. Only the Python standard library is used; no network access is made.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Union

__all__ = [
    "POLICIES",
    "ComponentDecision",
    "Compound",
    "LicenseTerm",
    "PolicyReport",
    "SpdxError",
    "SpdxSyntaxError",
    "SpdxUnknownOperatorError",
    "evaluate_policy",
    "evaluate_spdx",
    "parse_spdx",
]

POLICIES: tuple[str, ...] = ("allowlist", "denylist", "copyleft")

COPYLEFT_PREFIXES: tuple[str, ...] = (
    "GPL-",
    "LGPL-",
    "AGPL-",
    "MPL-",
    "EPL-",
    "CDDL-",
    "EUPL-",
    "OSL-",
    "CC-BY-SA-",
)

MAX_DEPTH = 64

_OPERATORS = ("AND", "OR", "WITH")
_WORD_RE = re.compile(r"[^\s()]+")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class SpdxError(ValueError):
    """Base error for SPDX expression problems."""


class SpdxSyntaxError(SpdxError):
    """The SPDX expression is malformed."""


class SpdxUnknownOperatorError(SpdxSyntaxError):
    """The SPDX expression uses an operator that is not AND, OR or WITH."""


@dataclass(frozen=True)
class LicenseTerm:
    """A license identifier, optionally qualified with ``WITH`` an exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class Compound:
    """An ``AND`` or ``OR`` combination of two or more sub-expressions."""

    operator: str
    children: tuple["Node", ...]


Node = Union[LicenseTerm, Compound]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    text: str
    pos: int


def _tokenize(expression: object) -> list[_Token]:
    if not isinstance(expression, str):
        raise SpdxSyntaxError("license expression must be a string")
    tokens: list[_Token] = []
    i = 0
    while i < len(expression):
        ch = expression[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(_Token(ch, ch, i))
            i += 1
        else:
            word = _WORD_RE.match(expression, i).group(0)  # type: ignore[union-attr]
            if word in _OPERATORS:
                tokens.append(_Token("op", word, i))
            elif word.upper() in _OPERATORS:
                raise SpdxUnknownOperatorError(
                    f"operator {word!r} must be uppercase at position {i}"
                )
            elif _ID_RE.fullmatch(word):
                tokens.append(_Token("id", word, i))
            else:
                raise SpdxSyntaxError(
                    f"invalid character in license expression at position {i}: {word!r}"
                )
            i += len(word)
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._or_expr(0)
        if self._pos != len(self._tokens):
            tok = self._tokens[self._pos]
            raise SpdxSyntaxError(f"unexpected {tok.text!r} at position {tok.pos}")
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token | None:
        tok = self._peek()
        if tok is not None:
            self._pos += 1
        return tok

    def _match_op(self, name: str) -> bool:
        tok = self._peek()
        if tok is None or tok.kind == ")":
            return False
        if tok.kind == "id":
            raise SpdxUnknownOperatorError(
                f"unknown operator or missing operator before {tok.text!r} at position {tok.pos}"
            )
        if tok.kind == "op" and tok.text == name:
            self._pos += 1
            return True
        return False

    def _or_expr(self, depth: int) -> Node:
        children = [self._and_expr(depth)]
        while self._match_op("OR"):
            children.append(self._and_expr(depth))
        return children[0] if len(children) == 1 else Compound("OR", tuple(children))

    def _and_expr(self, depth: int) -> Node:
        children = [self._with_expr(depth)]
        while self._match_op("AND"):
            children.append(self._with_expr(depth))
        return children[0] if len(children) == 1 else Compound("AND", tuple(children))

    def _with_expr(self, depth: int) -> Node:
        node = self._primary(depth)
        if self._match_op("WITH"):
            tok = self._next()
            if tok is None or tok.kind != "id":
                raise SpdxSyntaxError("WITH must be followed by an exception identifier")
            return LicenseTerm(node.license_id, tok.text)  # type: ignore[union-attr]
        return node

    def _primary(self, depth: int) -> Node:
        tok = self._next()
        if tok is None:
            raise SpdxSyntaxError("unexpected end of license expression")
        if tok.kind == "id":
            return LicenseTerm(tok.text)
        if tok.kind == "(":
            if depth >= MAX_DEPTH:
                raise SpdxSyntaxError(f"parentheses nested deeper than {MAX_DEPTH}")
            node = self._or_expr(depth + 1)
            close = self._next()
            if close is None or close.kind != ")":
                raise SpdxSyntaxError("unbalanced parentheses: missing ')'")
            nxt = self._peek()
            if nxt is not None and nxt.kind == "op" and nxt.text == "WITH":
                raise SpdxSyntaxError("WITH must directly follow a license identifier")
            return node
        raise SpdxSyntaxError(f"unexpected {tok.text!r} at position {tok.pos}")


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises SpdxSyntaxError for malformed input and SpdxUnknownOperatorError
    for operators other than AND, OR and WITH.
    """
    return _Parser(_tokenize(expression)).parse()


def _evaluate(node: Node, is_allowed: Callable[[str], bool]) -> bool:
    if isinstance(node, LicenseTerm):
        # An exception only relaxes obligations, so the policy decision is
        # made on the license identifier itself.
        return bool(is_allowed(node.license_id))
    results = [_evaluate(child, is_allowed) for child in node.children]
    return all(results) if node.operator == "AND" else any(results)


def evaluate_spdx(expression: str | Node, is_allowed: Callable[[str], bool]) -> bool:
    """Return whether the expression is satisfied when ``is_allowed`` permits ids."""
    node = expression if isinstance(expression, (LicenseTerm, Compound)) else parse_spdx(expression)
    return _evaluate(node, is_allowed)


def _is_copyleft(license_id: str) -> bool:
    base = license_id.rstrip("+").casefold()
    return any(base.startswith(prefix.casefold()) for prefix in COPYLEFT_PREFIXES)


@dataclass(frozen=True)
class ComponentDecision:
    component: str
    expression: str
    policy: str
    status: str  # "pass", "fail" or "review"
    reason: str


@dataclass(frozen=True)
class PolicyReport:
    policy: str
    decisions: tuple[ComponentDecision, ...]

    @property
    def ok(self) -> bool:
        return all(decision.status == "pass" for decision in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.status != "pass")


def evaluate_policy(
    components: Mapping[str, str] | Iterable[tuple[str, str]],
    policy: str,
    licenses: Iterable[str] = (),
) -> PolicyReport:
    """Decide each component against a license policy.

    ``components`` maps component names to SPDX expressions (or yields such
    pairs). ``allowlist`` passes when the expression can be satisfied using
    only ``licenses``; ``denylist`` passes when it can be satisfied without
    any of ``licenses``; ``copyleft`` passes when it can be satisfied without
    a copyleft license and otherwise returns ``review``. Malformed expressions
    fail closed with status ``fail``.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    listed = {lid.casefold() for lid in licenses}
    pairs = components.items() if isinstance(components, Mapping) else components

    decisions: list[ComponentDecision] = []
    for name, expression in pairs:
        try:
            node = parse_spdx(expression)
        except SpdxError as exc:
            decisions.append(
                ComponentDecision(
                    name, str(expression), policy, "fail", f"{type(exc).__name__}: {exc}"
                )
            )
            continue

        if policy == "allowlist":
            passed = _evaluate(node, lambda lid: lid.casefold() in listed)
            status = "pass" if passed else "fail"
            reason = (
                "expression satisfied by allowlisted licenses"
                if passed
                else "expression not satisfiable with allowlisted licenses"
            )
        elif policy == "denylist":
            passed = _evaluate(node, lambda lid: lid.casefold() not in listed)
            status = "pass" if passed else "fail"
            reason = (
                "expression satisfiable without denylisted licenses"
                if passed
                else "every alternative uses a denylisted license"
            )
        else:
            passed = _evaluate(node, lambda lid: not _is_copyleft(lid))
            status = "pass" if passed else "review"
            reason = (
                "expression satisfiable without copyleft licenses"
                if passed
                else "requires a copyleft license; manual review needed"
            )
        decisions.append(ComponentDecision(name, expression, policy, status, reason))

    return PolicyReport(policy=policy, decisions=tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_spdx` turns an SPDX license expression into a small AST with a
recursive-descent parser.  Grammar (precedence: WITH > AND > OR)::

    expr    := and_expr ( "OR" and_expr )*
    and_expr := with_expr ( "AND" with_expr )*
    with_expr := primary [ "WITH" exception_id ]
    primary := ( license_id [ "+" ] ) | "(" expr ")"

Malformed expressions and unknown operators raise :class:`SpdxSyntaxError`
(fail-closed).

Policy decisions are per license term, using three verdicts ordered from best
to worst: ``allow`` < ``review`` < ``deny``.

- A term ``ID WITH EXC`` is first looked up as a whole.  If no list names the
  whole term, the license ``ID`` alone decides.
- For a single license id: ``deny`` if it is on the denylist or on no list,
  ``review`` if on the review list, ``allow`` if on the allowlist.  The
  denylist wins when several lists name the id.
- ``OR`` takes the best verdict of its operands, ``AND`` the worst.

Identifiers match case-insensitively.  Each component of an inventory is
judged on its own: a component whose license is missing or malformed is denied
with a reason and the remaining components are still judged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxSyntaxError",
    "LicenseTerm",
    "AndNode",
    "OrNode",
    "parse_spdx",
    "LicensePolicy",
    "LicenseEvaluation",
    "evaluate_expression",
    "ComponentDecision",
    "GateResult",
    "check_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_MAX_DEPTH = 64
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|(\+)|([A-Za-z0-9][A-Za-z0-9.\-]*)|(\S))")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class LicenseTerm:
    """A license id with optional ``+`` (or later) and optional exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def base_text(self) -> str:
        return self.license_id + ("+" if self.or_later else "")

    def text(self) -> str:
        base = self.base_text()
        return f"{base} WITH {self.exception}" if self.exception else base


@dataclass(frozen=True)
class AndNode:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class OrNode:
    items: tuple[Any, ...]


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise SpdxSyntaxError("license expression must be a string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(f"unexpected input at position {pos}")
        pos = match.end()
        lparen, rparen, plus, word, other = match.groups()
        if lparen:
            tokens.append(("LPAREN", "("))
        elif rparen:
            tokens.append(("RPAREN", ")"))
        elif plus:
            tokens.append(("PLUS", "+"))
        elif word:
            tokens.append(("WORD", word))
        elif other:
            if other in "&|!,;/":
                raise SpdxSyntaxError(f"unknown operator {other!r}")
            raise SpdxSyntaxError(f"unexpected character {other!r}")
    tokens.append(("END", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _peek(self) -> tuple[str, str]:
        return self._tokens[self._pos]

    def _advance(self) -> tuple[str, str]:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> Any:
        node = self._expr()
        kind, value = self._peek()
        if kind != "END":
            raise SpdxSyntaxError(self._unexpected(kind, value))
        return node

    def _unexpected(self, kind: str, value: str) -> str:
        if kind == "END":
            return "unexpected end of expression"
        if kind == "WORD" and value.isupper() and value not in _OPERATORS:
            return f"unknown operator {value!r}"
        return f"unexpected token {value!r}"

    def _expr(self) -> Any:
        items = [self._and()]
        while self._peek() == ("WORD", "OR"):
            self._advance()
            items.append(self._and())
        return items[0] if len(items) == 1 else OrNode(tuple(items))

    def _and(self) -> Any:
        items = [self._with()]
        while self._peek() == ("WORD", "AND"):
            self._advance()
            items.append(self._with())
        return items[0] if len(items) == 1 else AndNode(tuple(items))

    def _with(self) -> Any:
        starts_group = self._peek()[0] == "LPAREN"
        node = self._primary()
        if self._peek() == ("WORD", "WITH"):
            self._advance()
            kind, value = self._peek()
            if kind != "WORD":
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            if value in _OPERATORS:
                raise SpdxSyntaxError(f"unexpected operator {value!r} after WITH")
            self._advance()
            if starts_group or not isinstance(node, LicenseTerm) or node.exception:
                raise SpdxSyntaxError("WITH must follow a single license id")
            if self._peek() == ("PLUS", "+"):
                raise SpdxSyntaxError("'+' is not allowed on an exception id")
            node = LicenseTerm(node.license_id, node.or_later, value)
        return node

    def _primary(self) -> Any:
        kind, value = self._advance()
        if kind == "LPAREN":
            self._depth += 1
            if self._depth > _MAX_DEPTH:
                raise SpdxSyntaxError("expression nesting is too deep")
            node = self._expr()
            if self._peek()[0] != "RPAREN":
                raise SpdxSyntaxError("unbalanced parentheses: missing ')'")
            self._advance()
            self._depth -= 1
            return node
        if kind == "WORD" and value not in _OPERATORS:
            or_later = False
            if self._peek() == ("PLUS", "+"):
                self._advance()
                or_later = True
            return LicenseTerm(value, or_later)
        if kind == "RPAREN":
            raise SpdxSyntaxError("unbalanced parentheses: unexpected ')'")
        if kind == "END":
            raise SpdxSyntaxError("unexpected end of expression")
        raise SpdxSyntaxError(self._unexpected(kind, value))


def parse_spdx(text: str) -> Any:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for empty, malformed or unbalanced input
    and for unknown operators.
    """
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = frozenset(
                str(v).strip().upper() for v in getattr(self, name)
            )
            object.__setattr__(self, name, values)

    def classify(self, key: str) -> str | None:
        """Verdict for an exact id/expression on the lists, or ``None``."""
        key = key.upper()
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class LicenseEvaluation:
    expression: str
    verdict: str
    reason: str


def _id_forms(license_id: str, or_later: bool) -> list[str]:
    """Lookup forms for a license id: with ``+`` first when present."""
    return [license_id + "+", license_id] if or_later else [license_id]


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    forms = _id_forms(term.license_id, term.or_later)
    if term.exception is not None:
        # The whole term is looked up first; only if no list names it does
        # the license id alone decide.
        for form in forms:
            key = f"{form} WITH {term.exception}"
            verdict = policy.classify(key)
            if verdict is not None:
                return verdict, f"'{key}' is named on the {_LIST_NAMES[verdict]} list"
    for form in forms:
        verdict = policy.classify(form)
        if verdict is not None:
            return verdict, f"'{form}' is on the {_LIST_NAMES[verdict]} list"
    return DENY, f"'{term.text()}' is on no policy list"


_LIST_NAMES = {ALLOW: "allowlist", REVIEW: "copyleft-review", DENY: "denylist"}


def _decide_node(node: Any, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, LicenseTerm):
        return _decide_term(node, policy)
    results = [_decide_node(item, policy) for item in node.items]
    if isinstance(node, OrNode):
        verdict, reason = min(results, key=lambda r: _RANK[r[0]])
        return verdict, f"OR takes best of parts: {reason}"
    verdict, reason = max(results, key=lambda r: _RANK[r[0]])
    return verdict, f"AND takes worst of parts: {reason}"


def evaluate_expression(text: str, policy: LicensePolicy) -> LicenseEvaluation:
    """Evaluate one SPDX expression against ``policy``.

    Raises :class:`SpdxSyntaxError` if the expression is malformed.
    """
    node = parse_spdx(text)
    verdict, reason = _decide_node(node, policy)
    return LicenseEvaluation(expression=text, verdict=verdict, reason=reason)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    verdict: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(d.verdict == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == REVIEW)


def check_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateResult:
    """Judge each component's license expression against ``policy``.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license``.  Missing or malformed licenses are denied with a reason;
    the other components are still judged.
    """
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", ""))
        version = component.get("version")
        license_expr = component.get("license")
        if not isinstance(license_expr, str) or not license_expr.strip():
            verdict, reason = DENY, "license is missing"
        else:
            try:
                result = evaluate_expression(license_expr, policy)
                verdict, reason = result.verdict, result.reason
            except SpdxSyntaxError as exc:
                verdict, reason = DENY, f"malformed license expression: {exc}"
        decisions.append(
            ComponentDecision(name, version, license_expr, verdict, reason)
        )
    return GateResult(tuple(decisions))

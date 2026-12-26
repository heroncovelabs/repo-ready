"""SPDX license expression evaluator and repository dependency license gate.

Expressions are parsed with a recursive-descent parser implementing the SPDX
expression grammar (operator precedence: WITH binds tightest, then AND, then OR)::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id "+"? | "(" expression ")"

Malformed expressions and unknown operators raise :class:`SpdxExpressionError`
(or its subclasses). The gate treats every such failure as a denial.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = ("AND", "OR", "WITH")
_LICENSE_ID_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?$")
_EXCEPTION_ID_RE = re.compile(r"^[A-Za-z0-9.\-]+$")

DEFAULT_COPYLEFT_IDS: frozenset[str] = frozenset(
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
        "MPL-2.0",
        "EPL-2.0",
    }
)


class SpdxExpressionError(ValueError):
    """Raised for any expression that cannot be parsed. Fail-closed."""


class SpdxSyntaxError(SpdxExpressionError):
    """The expression is syntactically malformed."""


class SpdxUnknownOperatorError(SpdxExpressionError):
    """The expression uses an operator that is not part of SPDX."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with the ``+`` (or-later) suffix."""

    license_id: str
    or_later: bool = False

    @property
    def key(self) -> str:
        return self.license_id + ("+" if self.or_later else "")


@dataclass(frozen=True)
class WithExpr:
    """A license identifier qualified by an SPDX exception."""

    license: LicenseRef
    exception: str


@dataclass(frozen=True)
class AndExpr:
    terms: tuple["Node", ...]


@dataclass(frozen=True)
class OrExpr:
    terms: tuple["Node", ...]


Node = Union[LicenseRef, WithExpr, AndExpr, OrExpr]


@dataclass(frozen=True)
class _Token:
    kind: str  # "LPAREN", "RPAREN", "OP", "ID"
    value: str


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("LPAREN", ch))
            i += 1
        elif ch == ")":
            tokens.append(_Token("RPAREN", ch))
            i += 1
        else:
            start = i
            while i < n and not text[i].isspace() and text[i] not in "()":
                i += 1
            word = text[start:i]
            if word in _OPERATORS:
                tokens.append(_Token("OP", word))
            elif word.upper() in _OPERATORS:
                raise SpdxUnknownOperatorError(
                    f"unknown operator {word!r} (SPDX operators must be uppercase)"
                )
            else:
                tokens.append(_Token("ID", word))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._parse_or()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID":
                raise SpdxUnknownOperatorError(f"unknown operator {tok.value!r}")
            if tok.kind == "RPAREN":
                raise SpdxSyntaxError("unbalanced ')' in license expression")
            raise SpdxSyntaxError(f"unexpected {tok.value!r} in license expression")
        return node

    def _parse_or(self) -> Node:
        terms = [self._parse_and()]
        while self._is_op("OR"):
            self._advance()
            terms.append(self._parse_and())
        return terms[0] if len(terms) == 1 else OrExpr(tuple(terms))

    def _parse_and(self) -> Node:
        terms = [self._parse_with()]
        while self._is_op("AND"):
            self._advance()
            terms.append(self._parse_with())
        return terms[0] if len(terms) == 1 else AndExpr(tuple(terms))

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._is_op("WITH"):
            self._advance()
            if not isinstance(node, LicenseRef):
                raise SpdxSyntaxError("WITH must follow a license identifier")
            tok = self._peek()
            if tok is None or tok.kind != "ID" or not _EXCEPTION_ID_RE.match(tok.value):
                raise SpdxSyntaxError("WITH must be followed by an exception identifier")
            self._advance()
            node = WithExpr(node, tok.value)
        return node

    def _parse_primary(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise SpdxSyntaxError("unexpected end of license expression")
        if tok.kind == "LPAREN":
            self._advance()
            node = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise SpdxSyntaxError("missing ')' in license expression")
            self._advance()
            return node
        if tok.kind == "ID":
            self._advance()
            if not _LICENSE_ID_RE.match(tok.value):
                raise SpdxSyntaxError(f"invalid license identifier {tok.value!r}")
            or_later = tok.value.endswith("+")
            return LicenseRef(tok.value[:-1] if or_later else tok.value, or_later)
        if tok.kind == "OP":
            raise SpdxSyntaxError(f"unexpected operator {tok.value!r} in license expression")
        raise SpdxSyntaxError("unexpected ')' in license expression")

    def _is_op(self, name: str) -> bool:
        tok = self._peek()
        return tok is not None and tok.kind == "OP" and tok.value == name


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`SpdxUnknownOperatorError` for unrecognised operators.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError("license expression must be a string")
    try:
        return _Parser(_tokenize(text)).parse()
    except RecursionError as exc:
        raise SpdxSyntaxError("license expression is nested too deeply") from exc


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets (compared case-insensitively).

    Allowlist entries are license keys (``MIT``, ``GPL-2.0-only+``) or full
    ``"<id> WITH <exception>"`` strings. Anything not allowlisted is denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = DEFAULT_COPYLEFT_IDS

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            values = frozenset(v.strip().casefold() for v in getattr(self, name))
            object.__setattr__(self, name, values)


def _leaf_status(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, WithExpr):
        lic = node.license
        exception = node.exception.casefold()
        full = f"{lic.key} WITH {node.exception}".casefold()
    else:
        lic = node
        exception = None
        full = None
    key = lic.key.casefold()
    bare = lic.license_id.casefold()

    if bare in policy.denylist or key in policy.denylist:
        return DENY
    if exception is not None and exception in policy.denylist:
        return DENY
    if full is not None and full in policy.denylist:
        return DENY

    if full is not None and full in policy.allowlist:
        return ALLOW
    if key not in policy.allowlist:
        return DENY
    if bare in policy.copyleft_review:
        return REVIEW
    return ALLOW


def evaluate_expression(expression: Node | str, policy: LicensePolicy) -> str:
    """Evaluate an expression to ``"allow"``, ``"review"`` or ``"deny"``.

    AND yields the weakest term status and OR the strongest, with the ordering
    deny < review < allow. Parse errors propagate as :class:`SpdxExpressionError`.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate_node(node, policy)


def _evaluate_node(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, (LicenseRef, WithExpr)):
        return _leaf_status(node, policy)
    statuses = [_evaluate_node(term, policy) for term in node.terms]
    if isinstance(node, AndExpr):
        return min(statuses, key=_RANK.__getitem__)
    return max(statuses, key=_RANK.__getitem__)


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license_expression: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license_expression: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component. Missing or malformed licenses are denied (fail-closed)."""

    def make(decision: str, reason: str) -> ComponentDecision:
        return ComponentDecision(
            component.name,
            component.version,
            component.license_expression,
            decision,
            reason,
        )

    expression = component.license_expression
    if expression is None or not expression.strip():
        return make(DENY, "no license declared")
    try:
        status = evaluate_expression(expression, policy)
    except SpdxExpressionError as exc:
        return make(DENY, f"invalid license expression: {exc}")
    reasons = {
        ALLOW: "license expression satisfies policy",
        REVIEW: "copyleft license requires review",
        DENY: "license expression violates policy",
    }
    return make(status, reasons[status])


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component in an inventory. The gate passes only if all are allowed."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

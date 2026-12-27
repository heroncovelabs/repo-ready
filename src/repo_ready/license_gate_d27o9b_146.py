"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

``AND`` binds tighter than ``OR``, parentheses group, and ``WITH`` attaches
an exception to a single license id.  Operators are accepted in all upper or
all lower case, as SPDX allows.  Anything else -- unbalanced parentheses,
dangling operators, stray characters, or an unknown operator such as ``XOR``
between two licenses -- raises :class:`SpdxExpressionError`.

:func:`evaluate_components` checks a component inventory against a
:class:`LicensePolicy`.  Each license id resolves to one decision:

- ``deny`` when it is on the denylist or on none of the lists (fail closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

The denylist wins over the other lists.  A ``X WITH Y`` term is looked up
as the full ``"X WITH Y"`` string first and as the bare license ``X``
otherwise, so a policy may allow e.g. ``GPL-2.0-only WITH
Classpath-exception-2.0`` while still denying plain GPL.  ``OR`` lets the
consumer pick the most permissive option and ``AND`` imposes the most
restrictive one.  A missing license or a malformed expression is denied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_DECISION_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.\-:]*\+?))")


class SpdxExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseRef:
    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpr:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpr:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(op) for op in self.operands)


Expression = Union[LicenseRef, AndExpr, OrExpr]


def _wrap(node: Expression) -> str:
    return str(node) if isinstance(node, LicenseRef) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SpdxExpressionError(
                f"unexpected character {text[pos:].lstrip()[:1]!r} at offset {pos}"
            )
        token = match.group("paren") or match.group("word")
        if token.upper() in _OPERATORS:
            if token not in (token.upper(), token.lower()):
                raise SpdxExpressionError(f"operator {token!r} must be all upper or all lower case")
            token = token.upper()
        tokens.append(token)
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise SpdxExpressionError("unbalanced ')'")
            if token == "(":
                raise SpdxExpressionError("expected an operator before '('")
            raise SpdxExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._advance() != ")":
                raise SpdxExpressionError("expected ')'")
            return node
        license_id = self._expect_identifier(token, "license id")
        if self._peek() != "WITH":
            return LicenseRef(license_id)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception id")
        return LicenseRef(license_id, exception)

    @staticmethod
    def _expect_identifier(token: str, what: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise SpdxExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`SpdxExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise SpdxExpressionError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(name.strip().casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists matched case-insensitively against SPDX ids."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, term: LicenseRef) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} is copyleft and needs review"
            if key in self.allowlist:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not on any policy list"


def evaluate_expression(node: Expression, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return the decision for ``node`` and the reasons behind it."""
    if isinstance(node, LicenseRef):
        decision, reason = policy.decide(node)
        return decision, [reason]
    results = [evaluate_expression(op, policy) for op in node.operands]
    pick = min if isinstance(node, OrExpr) else max
    decision = pick((d for d, _ in results), key=_DECISION_RANK.__getitem__)
    reasons = [reason for d, rs in results if d == decision for reason in rs]
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(REVIEW)

    @property
    def status(self) -> str:
        """``fail`` if anything is denied, ``review`` if anything needs review, else ``pass``."""
        if self.denied:
            return "fail"
        return "review" if self.needs_review else "pass"

    @property
    def passed(self) -> bool:
        return self.status != "fail"


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one ``{"name", "version", "license"}`` component, failing closed."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("no license declared",))
    try:
        node = parse_expression(expression)
    except SpdxExpressionError as exc:
        return ComponentDecision(name, version, expression, DENY, (f"invalid SPDX expression: {exc}",))
    decision, reasons = evaluate_expression(node, policy)
    return ComponentDecision(name, version, expression, decision, tuple(reasons))


def evaluate_components(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate a component inventory and return the per-component gate report."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))

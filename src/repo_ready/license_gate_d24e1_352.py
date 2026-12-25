"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an AST with a recursive-descent parser following the SPDX
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license ["WITH" exception] | "(" expression ")"

``AND`` binds tighter than ``OR``, parentheses group and ``WITH`` attaches an
exception to a single license identifier.  Operators are case-sensitive as
the SPDX specification requires; license identifiers match
case-insensitively.  Anything else -- an unknown operator such as ``XOR`` or
``and``, a stray character, unbalanced parentheses, a dangling operator or an
empty expression -- raises :class:`LicenseExpressionError`.

:func:`satisfies` checks whether an expression can be honoured using only a
set of allowed licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` to a component inventory and returns one
:class:`ComponentDecision` per component:

- each license in an expression is ``deny`` when on the denylist, ``review``
  when on the copyleft-review list, ``allow`` when on the allowlist, and
  ``deny`` when unlisted (fail-closed).  A ``LICENSE WITH EXCEPTION`` term is
  looked up as written first and falls back to its base license;
- ``OR`` takes the most permissive alternative, ``AND`` the most restrictive
  operand;
- a missing or malformed expression is ``deny``.

The gate :attr:`GateResult.status` is ``fail`` if any component is denied,
``review`` if any needs copyleft review, and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateResult",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.:\-]+\+?)|(\S))")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?(?:LicenseRef-)?[A-Za-z0-9.\-]+\+?"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally ``WITH`` an exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(op, AndExpression) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render(op, OrExpression) for op in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render(node: Expression, parent: type) -> str:
    if parent is AndExpression and isinstance(node, OrExpression):
        return f"({node})"
    return str(node)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        stray = match.group(4)
        if stray is not None:
            raise LicenseExpressionError(
                f"unexpected character {stray!r} at offset {match.start(4)}"
            )
        tokens.append(match.group(match.lastindex or 0))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(
                f"unknown operator {token!r}; expected AND, OR or WITH"
            )
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression; expected {expected}")
        self._index += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._with_expression()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expression())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _with_expression(self) -> Expression:
        if self._peek() == "(":
            self._index += 1
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier")
            return node
        license_id = self._identifier("license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._index += 1
        return LicenseTerm(license_id, self._identifier("exception identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or token in ("(", ")") or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _as_expression(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def satisfies(expression: str | Expression, allowed: Iterable[str]) -> bool:
    """Return whether ``expression`` can be honoured using only ``allowed``.

    A ``WITH`` term is satisfied when either the term as written or its base
    license is allowed.
    """
    allowed_keys = {_key(name) for name in allowed}

    def check(node: Expression) -> bool:
        if isinstance(node, LicenseTerm):
            return _key(str(node)) in allowed_keys or _key(node.license_id) in allowed_keys
        if isinstance(node, AndExpression):
            return all(check(op) for op in node.operands)
        return any(check(op) for op in node.operands)

    return check(_as_expression(expression))


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists checked in order: denylist, copyleft review, allowlist."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(x) for x in getattr(self, name)))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = _key(candidate)
            if key in self.denylist:
                return DENY, f"{candidate} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} requires copyleft review"
            if key in self.allowlist:
                return ALLOW, f"{candidate} is allowlisted"
        return DENY, f"{term} is not on any policy list"


def evaluate_expression(
    expression: str | Expression, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that drove it.

    ``OR`` picks the most permissive alternative, ``AND`` the most
    restrictive operand (reporting every operand that shares that decision).
    """

    def evaluate(node: Expression) -> tuple[str, tuple[str, ...]]:
        if isinstance(node, LicenseTerm):
            decision, reason = policy.classify(node)
            return decision, (reason,)
        results = [evaluate(op) for op in node.operands]
        if isinstance(node, OrExpression):
            return min(results, key=lambda result: _RANK[result[0]])
        worst = max(results, key=lambda result: _RANK[result[0]])[0]
        reasons = tuple(r for decision, rs in results if decision == worst for r in rs)
        return worst, reasons

    return evaluate(_as_expression(expression))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        worst = max((_RANK[d.decision] for d in self.decisions), default=_RANK[ALLOW])
        return {0: "pass", 1: "review", 2: "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateResult:
    """Decide every component of an inventory against ``policy``.

    Each component is a mapping with ``name``, an optional ``version`` and a
    ``license`` SPDX expression.  Missing or malformed expressions are denied.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        if not isinstance(expression, str) or not expression.strip():
            decision, reasons = DENY, ("no license expression declared",)
            expression = ""
        else:
            try:
                decision, reasons = evaluate_expression(expression, policy)
            except LicenseExpressionError as error:
                decision, reasons = DENY, (f"malformed license expression: {error}",)
        decisions.append(ComponentDecision(name, version, expression, decision, reasons))
    return GateResult(tuple(decisions))

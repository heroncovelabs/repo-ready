"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := term ( "AND" term )*
    term       := "(" expression ")" | license-id [ "WITH" exception-id ]

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are case-sensitive upper-case keywords; anything else where an
operator is expected (``XOR``, ``and``, ``&``...) is rejected.  Every syntax
problem raises :class:`LicenseExpressionError` -- nothing is ever guessed.

:func:`evaluate_expression` answers whether an expression can be satisfied
with a set of accepted licenses (``OR`` needs one operand, ``AND`` needs
both).  :func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list
of components and returns one :class:`ComponentDecision` per component:

- a license on the denylist is ``deny`` (the denylist wins over every other
  list);
- a license on the allowlist is ``allow``;
- a license on the copyleft-review list is ``review``;
- any other license is ``deny``, as is a missing or malformed expression
  (fail-closed).

For ``license WITH exception`` the combined form (for example
``"GPL-2.0-only WITH Classpath-exception-2.0"``) is looked up first and the
bare license is the fallback.  ``OR`` takes the most lenient operand decision
and ``AND`` the strictest.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Decisions ordered from most lenient to strictest.
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseId:
    license: str


@dataclass(frozen=True)
class WithException:
    license: str
    exception: str


@dataclass(frozen=True)
class AndExpr:
    left: "Expression"
    right: "Expression"


@dataclass(frozen=True)
class OrExpr:
    left: "Expression"
    right: "Expression"


Expression = Union[LicenseId, WithException, AndExpr, OrExpr]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            char = text[pos:].lstrip()[0]
            raise LicenseExpressionError(f"unexpected character {char!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self.text!r}")
        self.pos += 1
        return token

    def parse(self) -> Expression:
        if not self.tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError(f"unbalanced ')' in {self.text!r}")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r} in {self.text!r}")
        return node

    def _expression(self) -> Expression:
        node = self._and_expr()
        while self._peek() == "OR":
            self.pos += 1
            node = OrExpr(node, self._and_expr())
        return node

    def _and_expr(self) -> Expression:
        node = self._term()
        while self._peek() == "AND":
            self.pos += 1
            node = AndExpr(node, self._term())
        return node

    def _term(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r} in {self.text!r}")
            return node
        license_id = self._identifier(token, _LICENSE_ID_RE, "license identifier")
        if self._peek() != "WITH":
            return LicenseId(license_id)
        self.pos += 1
        exception = self._next("an exception identifier after WITH")
        return WithException(
            license_id, self._identifier(exception, _EXCEPTION_ID_RE, "exception identifier")
        )

    def _identifier(self, token: str, pattern: re.Pattern[str], kind: str) -> str:
        if token in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r} in {self.text!r}")
        if token.upper() in OPERATORS:
            raise LicenseExpressionError(
                f"operator {token!r} must be upper-case {token.upper()!r} in {self.text!r}"
            )
        if not pattern.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} {token!r} in {self.text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def _key(name: str) -> str:
    return name.lower()


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` licenses.

    A ``WITH`` term is satisfied by the combined ``"license WITH exception"``
    form or by the bare license.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {_key(name) for name in accepted}

    def satisfied(item: Expression) -> bool:
        if isinstance(item, LicenseId):
            return _key(item.license) in keys
        if isinstance(item, WithException):
            combined = f"{item.license} WITH {item.exception}"
            return _key(combined) in keys or _key(item.license) in keys
        if isinstance(item, AndExpr):
            return satisfied(item.left) and satisfied(item.right)
        return satisfied(item.left) or satisfied(item.right)

    return satisfied(node)


@dataclass(frozen=True)
class LicensePolicy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(item) for item in getattr(self, name)))

    def decide_license(self, license_name: str) -> tuple[str, str] | None:
        """Return ``(decision, reason)`` if ``license_name`` is on a list, else ``None``."""
        key = _key(license_name)
        if key in self.denylist:
            return DENY, f"{license_name} is on the denylist"
        if key in self.allowlist:
            return ALLOW, f"{license_name} is on the allowlist"
        if key in self.copyleft_review:
            return REVIEW, f"{license_name} requires copyleft review"
        return None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> str:
        """The strictest component decision (``allow`` for an empty inventory)."""
        return max((d.decision for d in self.decisions), key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseId):
        verdict = policy.decide_license(node.license)
        if verdict is None:
            return DENY, (f"{node.license} is not covered by the policy",)
        return verdict[0], (verdict[1],)
    if isinstance(node, WithException):
        combined = f"{node.license} WITH {node.exception}"
        verdict = policy.decide_license(combined)
        if verdict is not None:
            return verdict[0], (verdict[1],)
        return _decide(LicenseId(node.license), policy)
    left, right = _decide(node.left, policy), _decide(node.right, policy)
    if isinstance(node, OrExpr):
        # The consumer may pick either option: keep the most lenient one.
        return min(left, right, key=lambda item: DECISIONS.index(item[0]))
    decision = max(left[0], right[0], key=DECISIONS.index)
    return decision, left[1] + right[1]


def evaluate_component(name: str, expression: object, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a missing or malformed expression is denied."""
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, None, DENY, ("no license expression declared",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, expression, DENY, (f"invalid license expression: {exc}",))
    decision, reasons = _decide(node, policy)
    return ComponentDecision(name, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateResult:
    """Apply ``policy`` to components given as ``{"name": ..., "license": ...}`` mappings."""
    return GateResult(
        tuple(
            evaluate_component(str(component.get("name", "<unnamed>")), component.get("license"), policy)
            for component in components
        )
    )

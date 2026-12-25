"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``, then
``OR``, and parentheses group.  Operators are case-sensitive upper-case words;
anything else that appears where an operator is expected (``XOR``, ``and``,
``&``, ``/``) is rejected.  Every syntax problem raises
:class:`LicenseExpressionError`, so a malformed expression can never be
mistaken for an acceptable one.

:func:`satisfies` answers whether an expression can be honoured using only a
given set of licenses (``OR`` needs one operand, ``AND`` needs all of them).

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory -- a sequence of mappings with a ``name`` and a ``license``
expression -- and returns one :class:`ComponentDecision` per component.  Each
license term is classified as ``allow``, ``review`` (copyleft that needs legal
review) or ``deny``; the decision of an expression is the least severe operand
of an ``OR`` and the most severe operand of an ``AND``.  The gate fails
closed: unlisted licenses, missing expressions and malformed expressions are
all denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-:]+\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally ``+`` (or later) and ``WITH`` an exception."""

    identifier: str
    exception: str | None = None

    @property
    def key(self) -> str:
        """Case-insensitive lookup key for the whole term."""
        if self.exception is None:
            return self.identifier.casefold()
        return f"{self.identifier} WITH {self.exception}".casefold()


@dataclass(frozen=True)
class And:
    left: Expression
    right: Expression


@dataclass(frozen=True)
class Or:
    left: Expression
    right: Expression


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" identifier)?
        primary   := "(" or_expr ")" | identifier
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == "(" or token == ")":
                raise LicenseExpressionError(f"unexpected {token!r}")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} but the expression ended")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        expression = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._with_expr()
        while self._peek() == "AND":
            self._index += 1
            expression = And(expression, self._with_expr())
        return expression

    def _with_expr(self) -> Expression:
        expression = self._primary()
        if self._peek() == "WITH":
            self._index += 1
            if not isinstance(expression, License):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            exception = self._identifier(self._next("an exception identifier"))
            expression = License(expression.identifier, exception)
        return expression

    def _primary(self) -> Expression:
        token = self._next("a license identifier")
        if token == "(":
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        return License(self._identifier(token))

    @staticmethod
    def _identifier(token: str) -> str:
        if token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected an identifier, found {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be honoured using only ``accepted`` licenses.

    A term matches when its full form (``X WITH Y``) or its bare identifier is
    accepted; matching is case-insensitive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {name.casefold() for name in accepted}

    def visit(item: Expression) -> bool:
        if isinstance(item, And):
            return visit(item.left) and visit(item.right)
        if isinstance(item, Or):
            return visit(item.left) or visit(item.right)
        return item.key in keys or item.identifier.casefold() in keys

    return visit(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; entries may be bare ids or ``X WITH Y`` terms.

    A term is looked up by its full ``X WITH Y`` form first and then by its
    bare identifier; within each lookup the denylist wins over the
    copyleft-review list, which wins over the allowlist.  Terms on no list
    are denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            names = getattr(self, field)
            object.__setattr__(self, field, frozenset(name.casefold() for name in names))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in (term.key, term.identifier.casefold()):
            if key in self.deny:
                return DENY, "on denylist"
            if key in self.copyleft_review:
                return REVIEW, "copyleft requires review"
            if key in self.allow:
                return ALLOW, "on allowlist"
        return DENY, "not on allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component and the license terms behind it."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((item.decision for item in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        label = node.identifier if node.exception is None else f"{node.identifier} WITH {node.exception}"
        return decision, (f"{label}: {reason}",)
    left = _decide(node.left, policy)
    right = _decide(node.right, policy)
    if isinstance(node, Or):
        # The consumer may pick the least severe alternative.
        return left if _SEVERITY[left[0]] <= _SEVERITY[right[0]] else right
    worst = max(left[0], right[0], key=_SEVERITY.__getitem__)
    reasons = tuple(reason for side in (left, right) if side[0] == worst for reason in side[1])
    return worst, reasons


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of ``components`` against ``policy``, in input order."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        expression = component.get("license")
        if not isinstance(expression, str) or not expression.strip():
            decisions.append(ComponentDecision(name, "", DENY, ("missing license expression",)))
            continue
        try:
            decision, reasons = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"malformed license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``)::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators are matched case-sensitively, as the SPDX specification requires;
license identifiers match case-insensitively.  Anything the grammar does not
accept -- unbalanced parentheses, dangling or lowercase operators, unknown
operators such as ``XOR`` or ``&`` -- raises :class:`LicenseExpressionError`
so callers fail closed instead of guessing.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns one :class:`ComponentDecision` per component.  Each license term is
classified ``deny`` (denylist), ``allow`` (allowlist), ``review`` (copyleft
review list) or ``deny`` when unlisted; a term written with ``WITH`` is looked
up as a whole first, then by its base license.  ``AND`` takes the worst
decision of its operands, ``OR`` the best, and an unparseable expression is
denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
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
#: Decisions ordered from best to worst.
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<paren>[()])"
    r"|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)"
    r"|(?P<other>[^\sA-Za-z0-9.\-()]+)"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _render_operand(node: Expression) -> str:
    return str(node) if isinstance(node, LicenseTerm) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # pragma: no cover - the pattern covers every character
            raise LicenseExpressionError(f"unexpected character {text[position]!r}", position)
        kind = match.lastgroup
        value = match.group()
        if kind == "paren":
            tokens.append(_Token(value, value, position))
        elif kind == "word":
            if value in _OPERATORS:
                tokens.append(_Token("op", value, position))
            elif value.upper() in _OPERATORS:
                raise LicenseExpressionError(f"operator {value!r} must be uppercase", position)
            else:
                tokens.append(_Token("id", value, position))
        elif kind == "other":
            raise LicenseExpressionError(f"unknown operator {value!r}", position)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0
        self._end = len(text)

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _expect(self, kind: str, description: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {description}, got end of input", self._end)
        if token.kind != kind:
            raise LicenseExpressionError(f"expected {description}, got {token.value!r}", token.position)
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._accept_operator("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._or_expr()
            self._expect(")", "')'")
            return node
        license_id = self._expect("id", "a license identifier").value
        if self._accept_operator("WITH"):
            exception = self._expect("id", "an exception identifier").value
            return LicenseTerm(license_id, exception)
        return LicenseTerm(license_id)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _as_expression(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    A ``WITH`` term is satisfied when either the full term (for example
    ``GPL-2.0-only WITH Classpath-exception-2.0``) or its base license is accepted.
    """
    accepted_keys = {_normalize(entry) for entry in accepted}

    def visit(node: Expression) -> bool:
        if isinstance(node, LicenseTerm):
            return _normalize(str(node)) in accepted_keys or _normalize(node.license_id) in accepted_keys
        if isinstance(node, AndExpression):
            return all(visit(op) for op in node.operands)
        return any(visit(op) for op in node.operands)

    return visit(_as_expression(expression))


def _normalize(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers grouped by how the gate treats them.

    Entries may be plain identifiers or full ``WITH`` terms; matching is
    case-insensitive.  If an identifier appears in several lists the denylist
    wins, then the allowlist, then the copyleft review list.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            if isinstance(entries, str):
                raise TypeError(f"{name} must be a collection of identifiers, not a string")
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in entries))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license term."""
        for key in dict.fromkeys((_normalize(str(term)), _normalize(term.license_id))):
            if key in self.denylist:
                return DENY, f"{term} is on the denylist"
            if key in self.allowlist:
                return ALLOW, f"{term} is on the allowlist"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
        return DENY, f"{term} is not on the allowlist"


def evaluate_expression(
    expression: str | Expression, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons behind it.

    ``AND`` combines the reasons of all operands and keeps the worst decision;
    ``OR`` keeps the best operand (the first one on ties).
    """

    def visit(node: Expression) -> tuple[str, tuple[str, ...]]:
        if isinstance(node, LicenseTerm):
            decision, reason = policy.classify(node)
            return decision, (reason,)
        results = [visit(op) for op in node.operands]
        if isinstance(node, OrExpression):
            return min(results, key=lambda result: DECISIONS.index(result[0]))
        decision = max((result[0] for result in results), key=DECISIONS.index)
        return decision, tuple(reason for result in results for reason in result[1])

    return visit(_as_expression(expression))


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst decision across all components (``allow`` when empty)."""
        return max((d.decision for d in self.decisions), key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components given as mappings with ``name`` and ``license`` keys.

    A missing or malformed license expression is denied (fail-closed) with the
    parse error as its reason.
    """
    decisions = []
    for component in components:
        name = component.get("name", "<unnamed>")
        expression = component.get("license") or ""
        try:
            decision, reasons = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))

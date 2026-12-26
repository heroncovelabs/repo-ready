"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    expression := or_expr
    or_expr    := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ["WITH" exception-id]
    primary    := license-id | "(" expression ")"

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators must be written in upper case; anything else that is not a valid
identifier, parenthesis or operator -- including unknown operators such as
``XOR`` or ``&`` -- raises :class:`LicenseExpressionError` (fail closed).

:func:`satisfies` answers whether an expression can be honoured using only an
allowlisted set of licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to a
component inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` when it is on the denylist (the denylist wins over everything);
- ``allow`` when it is on the allowlist;
- ``review`` when it is on the copyleft-review list;
- ``deny`` otherwise -- unknown licenses are never silently accepted.

``OR`` lets the consumer pick the best option and ``AND`` imposes the worst
one (``allow < review < deny``).  A ``X WITH Y`` term is decided by its full
form when that is listed, otherwise by its base license.  Identifiers match
case-insensitively.  A malformed expression denies its component.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseId:
    identifier: str


@dataclass(frozen=True)
class WithException:
    license: LicenseId
    exception: str


@dataclass(frozen=True)
class And:
    operands: tuple["Expression", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Expression", ...]


Expression = Union[LicenseId, WithException, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    stripped_end = len(text.rstrip())
    while pos < stripped_end:
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            bad = text[pos:].lstrip()[:1]
            raise LicenseExpressionError(f"invalid character {bad!r} near offset {pos}")
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expr = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator or unexpected token {token!r}")
        return expr

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        expr = self._primary()
        if self._peek() == "WITH":
            self._next()
            if not isinstance(expr, LicenseId):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            exception = self._next()
            if exception in _OPERATORS or exception in ("(", ")"):
                raise LicenseExpressionError(f"expected exception id after WITH, got {exception!r}")
            expr = WithException(expr, exception)
        return expr

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expr = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return expr
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected license identifier, got {token!r}")
        return LicenseId(token)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _term_key(term: LicenseId | WithException) -> str:
    if isinstance(term, WithException):
        return f"{term.license.identifier} WITH {term.exception}".casefold()
    return term.identifier.casefold()


def _normalize(licenses: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in licenses)


def satisfies(expression: str | Expression, allowed: Iterable[str]) -> bool:
    """Return True when the expression can be honoured with ``allowed`` licenses only."""
    expr = parse_expression(expression) if isinstance(expression, str) else expression
    allowed_keys = _normalize(allowed)

    def check(node: Expression) -> bool:
        if isinstance(node, Or):
            return any(check(op) for op in node.operands)
        if isinstance(node, And):
            return all(check(op) for op in node.operands)
        if isinstance(node, WithException) and _term_key(node) in allowed_keys:
            return True
        base = node.license if isinstance(node, WithException) else node
        return _term_key(base) in allowed_keys

    return check(expr)


@dataclass(frozen=True)
class LicensePolicy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def _lookup(self, key: str) -> str | None:
        if key in self.denylist:
            return DENY
        if key in self.allowlist:
            return ALLOW
        if key in self.copyleft_review:
            return REVIEW
        return None

    def decide_term(self, term: LicenseId | WithException) -> str:
        """Decide a single license term (identifier or ``X WITH Y``)."""
        if isinstance(term, WithException):
            full = self._lookup(_term_key(term))
            if full is not None:
                return full
            term = term.license
        return self._lookup(_term_key(term)) or DENY


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {d.decision for d in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _render_term(term: LicenseId | WithException) -> str:
    if isinstance(term, WithException):
        return f"{term.license.identifier} WITH {term.exception}"
    return term.identifier


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``node`` and the terms that drove it."""
    if isinstance(node, (LicenseId, WithException)):
        return policy.decide_term(node), (_render_term(node),)
    results = [_decide(op, policy) for op in node.operands]
    rank = DECISIONS.index
    if isinstance(node, Or):
        target = min(rank(decision) for decision, _ in results)
    else:
        target = max(rank(decision) for decision, _ in results)
    terms: list[str] = []
    for decision, drivers in results:
        if rank(decision) == target:
            terms.extend(drivers)
            if isinstance(node, Or):
                break
    return DECISIONS[target], tuple(terms)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; malformed expressions are denied (fail closed)."""
    try:
        decision, terms = _decide(parse_expression(component.license), policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            component.name, component.version, str(component.license), DENY,
            (f"malformed license expression: {exc}",),
        )
    reasons = {
        ALLOW: f"allowed by {', '.join(terms)}",
        REVIEW: f"copyleft review required for {', '.join(terms)}",
        DENY: f"denied or unknown license {', '.join(terms)}",
    }
    return ComponentDecision(
        component.name, component.version, component.license, decision, (reasons[decision],)
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Apply ``policy`` to every component; mappings need ``name`` and ``license``."""
    decisions = []
    for item in components:
        if isinstance(item, Mapping):
            item = Component(
                name=str(item.get("name", "")),
                license=item.get("license", ""),
                version=str(item.get("version", "")),
            )
        decisions.append(evaluate_component(item, policy))
    return GateReport(tuple(decisions))

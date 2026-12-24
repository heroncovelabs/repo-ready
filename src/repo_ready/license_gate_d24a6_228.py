"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

so ``AND`` binds tighter than ``OR``, ``WITH`` attaches an exception to a
single license and parentheses group.  Operators are accepted in all upper or
all lower case, as SPDX allows.  Anything else -- an unknown operator such as
``XOR``, a stray character, unbalanced parentheses, a dangling operator or an
empty expression -- raises :class:`LicenseExpressionError`; nothing is
guessed.

:func:`evaluate` reports whether an expression is satisfiable using only a
given set of accepted license terms, and :func:`license_options` expands an
expression into the alternative term sets a consumer may comply with.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Each term is classified, in this order, as ``deny`` (on the
denylist), ``review`` (on the copyleft-review list), ``allow`` (on the
allowlist) or ``deny`` (unknown to the policy, fail-closed).  A term carrying
a ``WITH`` exception is first looked up as the full ``"<id> WITH <exception>"``
term and then by its license id alone.  An option takes the worst decision of
its terms and a component the best decision of its options, since ``OR`` lets
the consumer choose.  A malformed expression denies its component.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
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
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "license_options",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Worst decision last; an option takes the max, a component the min.
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_GATE_STATUS = {ALLOW: "pass", REVIEW: "review", DENY: "fail"}

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")
_LICENSE_ID_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?$")
_EXCEPTION_ID_RE = re.compile(r"^[A-Za-z0-9.\-]+$")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    @property
    def term(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Expression, ...]


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token is not None:
            tokens.append(token)
    return tokens


def _operator(token: str | None) -> str | None:
    if token is not None and (token.isupper() or token.islower()) and token.upper() in _OPERATORS:
        return token.upper()
    return None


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
        expr = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}; expected AND, OR or WITH")
        return expr

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while _operator(self._peek()) == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while _operator(self._peek()) == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        expr = self._primary()
        if _operator(self._peek()) != "WITH":
            return expr
        self._pos += 1
        if not isinstance(expr, License) or expr.exception is not None:
            raise LicenseExpressionError("WITH must follow a single license identifier")
        exception = self._next()
        if exception in "()" or _operator(exception) or not _EXCEPTION_ID_RE.match(exception):
            raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return License(expr.id, exception)

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expr = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return expr
        if token == ")":
            raise LicenseExpressionError("unexpected ')'")
        if _operator(token):
            raise LicenseExpressionError(f"unexpected operator {token!r}")
        if not _LICENSE_ID_RE.match(token):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        return License(token)


def parse_expression(text: str) -> Expression:
    """Parse ``text`` into an expression tree or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _as_expression(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def license_options(expression: str | Expression) -> list[frozenset[License]]:
    """Expand ``expression`` into its alternative sets of licenses to comply with."""
    expr = _as_expression(expression)
    if isinstance(expr, License):
        return [frozenset({expr})]
    if isinstance(expr, Or):
        options: list[frozenset[License]] = []
        for operand in expr.operands:
            for option in license_options(operand):
                if option not in options:
                    options.append(option)
        return options
    combined: list[frozenset[License]] = [frozenset()]
    for operand in expr.operands:
        combined = [left | right for left in combined for right in license_options(operand)]
    return list(dict.fromkeys(combined))


def evaluate(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` terms.

    A license with an exception is satisfied by its full ``"<id> WITH <exc>"``
    term or by its bare license id; matching is case-insensitive.
    """
    expr = _as_expression(expression)
    accepted_keys = {term.casefold() for term in accepted}

    def satisfied(node: Expression) -> bool:
        if isinstance(node, License):
            return node.term.casefold() in accepted_keys or node.id.casefold() in accepted_keys
        if isinstance(node, And):
            return all(satisfied(operand) for operand in node.operands)
        return any(satisfied(operand) for operand in node.operands)

    return satisfied(expr)


def _normalize_terms(terms: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(term.split()).casefold() for term in terms)


@dataclass(frozen=True)
class LicensePolicy:
    """License terms that are allowed, denied or need copyleft review."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_terms(self.allow))
        object.__setattr__(self, "deny", _normalize_terms(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize_terms(self.copyleft_review))

    def classify(self, license_: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in dict.fromkeys((license_.term.casefold(), license_.id.casefold())):
            if key in self.deny:
                return DENY, f"{license_.term} is on the denylist"
            if key in self.copyleft_review:
                return REVIEW, f"{license_.term} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{license_.term} is on the allowlist"
        return DENY, f"{license_.term} is not covered by the policy"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]
    selected: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        worst = max((d.decision for d in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)
        return _GATE_STATUS[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


def evaluate_component(
    name: str, expression: str, policy: LicensePolicy, version: str = ""
) -> ComponentDecision:
    """Decide whether a component licensed under ``expression`` passes ``policy``."""
    try:
        options = license_options(expression)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, str(expression), DENY, (f"malformed license expression: {exc}",))

    best: tuple[str, tuple[str, ...], tuple[str, ...]] | None = None
    for option in options:
        licenses = sorted(option, key=lambda lic: lic.term)
        verdicts = [policy.classify(lic) for lic in licenses]
        decision = max((v[0] for v in verdicts), key=_SEVERITY.__getitem__)
        candidate = (decision, tuple(v[1] for v in verdicts), tuple(lic.term for lic in licenses))
        if best is None or _SEVERITY[decision] < _SEVERITY[best[0]]:
            best = candidate
    assert best is not None
    decision, reasons, selected = best
    return ComponentDecision(name, version, expression, decision, reasons, selected)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to components given as ``name``/``version``/``license`` mappings.

    A component with a missing or non-string license is denied.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        if not isinstance(expression, str) or not expression.strip():
            decisions.append(ComponentDecision(name, version, "", DENY, ("missing license expression",)))
            continue
        decisions.append(evaluate_component(name, expression, policy, version))
    return GateReport(tuple(decisions))

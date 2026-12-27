"""SPDX license expression evaluator and dependency license policy gate.

The expression grammar follows SPDX 2.3 Annex D, restricted to the operators
this gate understands::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := atom ( "WITH" exception_id )?
    atom       := license_id [ "+" ] | "(" expression ")"

Operators are case-sensitive keywords. ``AND`` binds tighter than ``OR``.
Unknown operators, unbalanced parentheses, empty input and dangling operators
raise :class:`SpdxSyntaxError` (fail closed).

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, Union

__all__ = [
    "ALLOWLIST_DECISION",
    "COPYLEFT_IDS",
    "DENY_DECISION",
    "REVIEW_DECISION",
    "SpdxSyntaxError",
    "LicenseNode",
    "LicenseRef",
    "WithExpr",
    "AndExpr",
    "OrExpr",
    "parse_spdx",
    "evaluate_spdx",
    "referenced_license_ids",
    "Component",
    "ComponentDecision",
    "PolicyResult",
    "evaluate_policy",
]

ALLOWLIST_DECISION = "allow"
DENY_DECISION = "deny"
REVIEW_DECISION = "review"
ALLOW_DECISION = ALLOWLIST_DECISION

COPYLEFT_IDS: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
        "CDDL-1.0",
        "GPL-2.0",
        "GPL-3.0",
        "LGPL-2.1",
        "LGPL-3.0",
        "AGPL-3.0",
    }
)

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<plus>\+)
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-]*(?:[:][A-Za-z0-9.\-]+)?)
    """,
    re.VERBOSE,
)

_RESERVED_WORDS = frozenset({"AND", "OR", "WITH", "NOT", "XOR"})


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with a ``+`` (or-later) suffix."""

    license_id: str
    or_later: bool = False


@dataclass(frozen=True)
class WithExpr:
    """A license qualified by an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: LicenseRef
    exception: str


@dataclass(frozen=True)
class AndExpr:
    """Conjunction of two or more operands."""

    operands: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class OrExpr:
    """Disjunction of two or more operands."""

    operands: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseRef, WithExpr, AndExpr, OrExpr]


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise SpdxSyntaxError("expression must be a string")
    if not text.strip():
        raise SpdxSyntaxError("expression is empty")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SpdxSyntaxError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        kind = match.lastgroup
        value = match.group()
        pos = match.end()
        if kind == "ws":
            continue
        tokens.append((kind or "", value))
    return tokens


class _Parser:
    """Recursive-descent parser over the token list."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> LicenseNode:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover[1]!r}")
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._is_keyword("OR"):
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._with_expr()]
        while self._is_keyword("AND"):
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> LicenseNode:
        atom = self._atom()
        if self._is_keyword("WITH"):
            self._advance()
            if isinstance(atom, (OrExpr, AndExpr)):
                raise SpdxSyntaxError("WITH must follow a license identifier")
            exc = self._peek()
            if exc is None or exc[0] != "word" or exc[1].upper() in _RESERVED_WORDS:
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            self._advance()
            if isinstance(atom, LicenseRef) and atom.or_later:
                raise SpdxSyntaxError("'+' cannot be combined with WITH")
            return WithExpr(license=atom, exception=exc[1])  # type: ignore[arg-type]
        return atom

    def _atom(self) -> LicenseNode:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        kind, value = token
        if kind == "lparen":
            self._advance()
            inner = self._or_expr()
            closing = self._peek()
            if closing is None or closing[0] != "rparen":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            return inner
        if kind == "word":
            if value.upper() in _RESERVED_WORDS:
                raise SpdxSyntaxError(f"unexpected operator {value!r}")
            self._advance()
            or_later = False
            nxt = self._peek()
            if nxt is not None and nxt[0] == "plus":
                self._advance()
                or_later = True
            return LicenseRef(license_id=value, or_later=or_later)
        if kind == "rparen":
            raise SpdxSyntaxError("unexpected closing parenthesis")
        raise SpdxSyntaxError(f"unexpected token {value!r}")

    def _is_keyword(self, keyword: str) -> bool:
        token = self._peek()
        return token is not None and token[0] == "word" and token[1] == keyword


def parse_spdx(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: if the input is not a string, is empty, contains
            unknown operators, unbalanced parentheses or a dangling operator.
    """
    return _Parser(_tokenize(expression)).parse()


def referenced_license_ids(node: LicenseNode) -> frozenset[str]:
    """Return every license id (with exceptions excluded) used in a tree."""
    if isinstance(node, LicenseRef):
        return frozenset({node.license_id})
    if isinstance(node, WithExpr):
        return frozenset({node.license.license_id})
    ids: set[str] = set()
    for operand in node.operands:
        ids |= referenced_license_ids(operand)
    return frozenset(ids)


def evaluate_spdx(
    expression: str | LicenseNode,
    allowed: Iterable[str],
    exceptions_allowed: Iterable[str] = (),
) -> bool:
    """Return True when the expression is satisfied by the allowed licenses.

    A license id is satisfied when it is in ``allowed`` (case-insensitively).
    ``X WITH E`` is satisfied when ``X`` is allowed and ``E`` is in
    ``exceptions_allowed``. ``X+`` is satisfied when ``X`` is allowed.
    ``AND`` requires all operands, ``OR`` requires at least one.

    Raises:
        SpdxSyntaxError: if ``expression`` is malformed.
        TypeError: if ``allowed`` or ``exceptions_allowed`` is a bare string.
    """
    node = parse_spdx(expression) if isinstance(expression, str) else expression
    allowed_set = _lower_set(allowed, "allowed")
    exc_set = _lower_set(exceptions_allowed, "exceptions_allowed")
    return _satisfied(node, allowed_set, exc_set)


def _lower_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a collection of strings, not a string")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} entries must be strings")
        if value.strip():
            result.add(value.strip().lower())
    return frozenset(result)


def _satisfied(
    node: LicenseNode, allowed: frozenset[str], exceptions: frozenset[str]
) -> bool:
    if isinstance(node, LicenseRef):
        return node.license_id.lower() in allowed
    if isinstance(node, WithExpr):
        return (
            node.license.license_id.lower() in allowed
            and node.exception.lower() in exceptions
        )
    results = (_satisfied(op, allowed, exceptions) for op in node.operands)
    if isinstance(node, AndExpr):
        return all(results)
    return any(results)


@dataclass(frozen=True)
class Component:
    """A dependency with its declared SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component.

    Attributes:
        name: Component name.
        license_expression: The expression as declared.
        decision: ``"allow"``, ``"deny"`` or ``"review"``.
        reason: Short machine-readable reason, e.g. ``"allowlist"``.
        matched: Sorted license ids that drove the decision.
    """

    name: str
    license_expression: str
    decision: str
    reason: str
    matched: tuple[str, ...]


@dataclass(frozen=True)
class PolicyResult:
    """Outcome of evaluating a component inventory against the policy."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True when no component is denied or needs review."""
        return all(d.decision == ALLOW_DECISION for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY_DECISION)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW_DECISION)


def _coerce_component(item: object) -> Component:
    if isinstance(item, Component):
        comp = item
    elif isinstance(item, Mapping):
        name = item.get("name")
        expr = item.get("license")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("component name must be a non-empty string")
        if not isinstance(expr, str):
            raise ValueError(f"component {name!r} has no license expression")
        comp = Component(name=name.strip(), license_expression=expr)
    else:
        raise TypeError("components must be Component objects or mappings")
    if not comp.name.strip():
        raise ValueError("component name must be a non-empty string")
    return comp


def evaluate_policy(
    components: Sequence[Component | Mapping[str, str]] | Iterable[object],
    *,
    allowlist: Iterable[str],
    denylist: Iterable[str] = (),
    copyleft_review: bool = True,
    review_list: Iterable[str] = (),
) -> PolicyResult:
    """Evaluate each component's license expression against the policy.

    Per license id, in order: ``denylist`` denies; ``allowlist`` allows;
    copyleft ids (when ``copyleft_review`` is true) and ``review_list`` ids
    need review; any other id is not on the allowlist and is denied.

    Expression combination: an ``OR`` is allowed if any alternative is
    allowed (or else the best remaining decision is review); an ``AND``
    is denied if any operand is denied, reviewed if any operand needs
    review, and allowed only when all operands are allowed. A ``WITH``
    expression is classified by its license id.

    Raises:
        SpdxSyntaxError: if a component's expression is malformed.
        TypeError / ValueError: for malformed policy or component input.
    """
    allow = _lower_set(allowlist, "allowlist")
    deny = _lower_set(denylist, "denylist")
    review = _lower_set(review_list, "review_list")
    if not isinstance(copyleft_review, bool):
        raise TypeError("copyleft_review must be a bool")
    decisions: list[ComponentDecision] = []
    for item in components:
        comp = _coerce_component(item)
        node = parse_spdx(comp.license_expression)
        decision, reason = _decide(node, allow, deny, review, copyleft_review)
        matched = tuple(sorted(referenced_license_ids(node)))
        decisions.append(
            ComponentDecision(
                name=comp.name,
                license_expression=comp.license_expression,
                decision=decision,
                reason=reason,
                matched=matched,
            )
        )
    decisions.sort(key=lambda d: (d.name, d.license_expression))
    return PolicyResult(decisions=tuple(decisions))


def _id_decision(license_id: str, allow: frozenset[str], deny: frozenset[str],
                 review: frozenset[str], copyleft_review: bool) -> str:
    key = license_id.lower()
    if key in deny:
        return DENY_DECISION
    if key in allow:
        return ALLOW_DECISION
    if key in review:
        return REVIEW_DECISION
    if copyleft_review and key in _COPYLEFT_LOWER:
        return REVIEW_DECISION
    return DENY_DECISION


_COPYLEFT_LOWER: frozenset[str] = frozenset(c.lower() for c in COPYLEFT_IDS)

_RANK = {ALLOW_DECISION: 0, REVIEW_DECISION: 1, DENY_DECISION: 2}


def _decide(node: LicenseNode, allow: frozenset[str], deny: frozenset[str],
            review: frozenset[str], copyleft_review: bool) -> tuple[str, str]:
    if isinstance(node, LicenseRef):
        dec = _id_decision(node.license_id, allow, deny, review, copyleft_review)
        return dec, _reason(dec, node.license_id, allow, deny, review, copyleft_review)
    if isinstance(node, WithExpr):
        dec = _id_decision(node.license.license_id, allow, deny, review, copyleft_review)
        return dec, _reason(dec, node.license.license_id, allow, deny, review,
                            copyleft_review)
    decs = [_decide(op, allow, deny, review, copyleft_review) for op in node.operands]
    if isinstance(node, AndExpr):
        worst = max(decs, key=lambda pair: _RANK[pair[0]])
        return worst[0], worst[1]
    best = min(decs, key=lambda pair: _RANK[pair[0]])
    return best[0], best[1]


def _reason(decision: str, license_id: str, allow: frozenset[str],
            deny: frozenset[str], review: frozenset[str],
            copyleft_review: bool) -> str:
    key = license_id.lower()
    if key in deny:
        return "denylist"
    if key in allow:
        return "allowlist"
    if key in review:
        return "review_list"
    if decision == REVIEW_DECISION and copyleft_review:
        return "copyleft"
    return "not_allowlisted"

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an AST using a recursive-descent parser that supports
``AND``, ``OR``, ``WITH`` exceptions, a trailing ``+`` ("or later") and nested
parentheses.  ``AND`` binds tighter than ``OR``.  Malformed expressions and
unknown operators raise :class:`SpdxSyntaxError` (fail-closed).

:func:`evaluate_expression` decides whether an expression is acceptable under
an allowlist, denylist and copyleft-review policy.  ``OR`` is satisfied when
any operand is acceptable, ``AND`` only when every operand is acceptable.  A
``WITH`` term is judged by its license id and its exception id.

:func:`evaluate_inventory` applies the same policy to a component inventory
(a sequence of mappings with ``name`` and ``license``) and returns a
deterministic, JSON-ready report with one :class:`ComponentDecision` per
component.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "COPYLEFT_LICENSES",
    "ComponentDecision",
    "LicenseGatePolicy",
    "PolicyReport",
    "SpdxSyntaxError",
    "Decision",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


#: Strong and weak copyleft licenses (lower-case SPDX ids).  Used by the
#: copyleft-review policy to route components to manual review.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "gpl-2.0",
        "gpl-3.0",
        "lgpl-2.1",
        "lgpl-3.0",
        "agpl-3.0",
        "mpl-2.0",
        "epl-1.0",
        "epl-2.0",
        "cddl-1.0",
        "eupl-1.2",
    }
)

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+:]*)")


# ---------------------------------------------------------------- AST nodes


@dataclass(frozen=True)
class License:
    """A single license id, optionally with a ``+`` (or-later) marker."""

    id: str
    or_later: bool = False


@dataclass(frozen=True)
class With:
    """A license term qualified by an exception (``GPL-2.0 WITH Classpath``)."""

    license: License
    exception: str


@dataclass(frozen=True)
class And:
    """Conjunction of operands; all must be satisfied."""

    operands: tuple["Expr", ...]


@dataclass(frozen=True)
class Or:
    """Disjunction of operands; any one may be chosen."""

    operands: tuple["Expr", ...]


Expr = License | With | And | Or


# ------------------------------------------------------------------ parser


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("expression must be a string")
    if not text.strip():
        raise SpdxSyntaxError("empty license expression")
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if not match:
            bad = stripped[pos:].lstrip()[:1] or stripped[pos]
            raise SpdxSyntaxError(f"unexpected character {bad!r} in expression")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> Expr:
        node = self._or()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r}")
        return node

    def _or(self) -> Expr:
        operands = [self._and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and(self) -> Expr:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expr:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        if token == "(":
            self._advance()
            node = self._or()
            if self._peek() != ")":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            return node
        if token in _OPERATORS or token == ")":
            raise SpdxSyntaxError(f"unexpected token {token!r}")
        lic = self._license()
        if self._peek() == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc in _OPERATORS or exc in ("(", ")"):
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            self._advance()
            if exc.endswith("+"):
                raise SpdxSyntaxError(f"exception id {exc!r} cannot be or-later")
            return With(lic, exc)
        return lic

    def _license(self) -> License:
        token = self._advance()
        or_later = token.endswith("+")
        ident = token[:-1] if or_later else token
        if not ident or ident.endswith("+") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-:]*", ident):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        return License(ident, or_later)


def parse_expression(text: str) -> Expr:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for empty, malformed or unbalanced input,
    for operators used where a license is expected, and for unknown operator
    words (any all-caps word other than ``AND``/``OR``/``WITH`` used as an
    operator is rejected as an unknown operator).
    """
    tokens = _tokenize(text)
    for index, token in enumerate(tokens):
        # An all-caps alphabetic word in operator position (right after a
        # license id or a closing parenthesis) that is not a known operator is
        # an unknown operator, e.g. "MIT XOR Apache-2.0".
        if index > 0 and token.isupper() and token.isalpha() and token not in _OPERATORS:
            previous = tokens[index - 1]
            if previous == ")" or (previous not in _OPERATORS and previous != "("):
                raise SpdxSyntaxError(f"unknown operator {token!r}")
    return _Parser(tokens).parse()


# -------------------------------------------------------------- evaluation


class Decision:
    """Verdict strings returned for components."""

    ALLOW = "allow"
    DENY = "deny"
    REVIEW = "review"


@dataclass(frozen=True)
class LicenseGatePolicy:
    """Policy applied by :func:`evaluate_expression` and :func:`evaluate_inventory`.

    - ``allowlist``: if non-empty, a license must be in it to be allowed;
    - ``denylist``: licenses that are always denied;
    - ``copyleft_review``: if true, copyleft licenses yield ``review`` rather
      than ``allow``.
    All ids are compared case-insensitively.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: bool = True

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist"):
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, (set, frozenset, list, tuple)):
                raise TypeError(f"{name} must be a collection of license ids")
            normalized = frozenset(_norm_id(v) for v in value)
            object.__setattr__(self, name, normalized)
        if not isinstance(self.copyleft_review, bool):
            raise TypeError("copyleft_review must be a bool")


def _norm_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"license id must be a non-empty string, got {value!r}")
    return value.strip().lower()


def _rank(decision: str) -> int:
    return {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}[decision]


def _leaf_decision(node: Expr, policy: LicenseGatePolicy) -> tuple[str, str]:
    if isinstance(node, With):
        lic = node.license
        exc = _norm_id(node.exception)
    else:
        lic = node
        exc = None
    ident = lic.id.lower()
    if ident in policy.denylist:
        return Decision.DENY, f"{lic.id} is denied by policy"
    if exc is not None and exc in policy.denylist:
        return Decision.DENY, f"exception {node.exception} is denied by policy"
    if policy.allowlist and ident not in policy.allowlist:
        return Decision.DENY, f"{lic.id} is not in the allowlist"
    if policy.copyleft_review and ident in COPYLEFT_LICENSES:
        return Decision.REVIEW, f"{lic.id} is copyleft and needs review"
    return Decision.ALLOW, f"{lic.id} is permitted"


def _evaluate(node: Expr, policy: LicenseGatePolicy) -> tuple[str, str]:
    if isinstance(node, (License, With)):
        return _leaf_decision(node, policy)
    results = [_evaluate(op, policy) for op in node.operands]
    if isinstance(node, Or):
        best = min(results, key=lambda r: _rank(r[0]))
        return best
    worst = max(results, key=lambda r: _rank(r[0]))
    return worst


def evaluate_expression(expression: str, policy: LicenseGatePolicy | None = None) -> tuple[str, str]:
    """Evaluate an SPDX expression under ``policy``.

    Returns ``(decision, reason)`` where decision is one of
    :class:`Decision` values.  ``OR`` picks the least-restrictive operand,
    ``AND`` takes the most restrictive one.  Raises :class:`SpdxSyntaxError`
    for malformed expressions (fail-closed).
    """
    if policy is None:
        policy = LicenseGatePolicy()
    if not isinstance(policy, LicenseGatePolicy):
        raise TypeError("policy must be a LicenseGatePolicy")
    return _evaluate(parse_expression(expression), policy)


# --------------------------------------------------------------- inventory


@dataclass(frozen=True)
class ComponentDecision:
    """Per-component verdict."""

    name: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class PolicyReport:
    """Deterministic result of :func:`evaluate_inventory`."""

    decisions: tuple[ComponentDecision, ...]
    totals: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(d.decision == Decision.ALLOW for d in self.decisions)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "totals": dict(self.totals),
            "components": [
                {
                    "name": d.name,
                    "license": d.license,
                    "decision": d.decision,
                    "reason": d.reason,
                }
                for d in self.decisions
            ],
        }


def _component_fields(component: object) -> tuple[str, str]:
    if not isinstance(component, Mapping):
        raise TypeError("each component must be a mapping with 'name' and 'license'")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"component name must be a non-empty string, got {name!r}")
    lic = component.get("license")
    if not isinstance(lic, str) or not lic.strip():
        raise ValueError(f"component {name!r} has no license expression")
    return name.strip(), lic.strip()


def evaluate_inventory(
    components: Iterable[Mapping[str, object]],
    policy: LicenseGatePolicy | None = None,
) -> PolicyReport:
    """Apply ``policy`` to every component and return a :class:`PolicyReport`.

    Each component is a mapping with a non-empty ``name`` and ``license``
    expression.  Malformed expressions are denied (fail-closed) with the parse
    error as reason rather than aborting the whole inventory.  Components are
    reported sorted by name, then license.
    """
    if policy is None:
        policy = LicenseGatePolicy()
    if not isinstance(policy, LicenseGatePolicy):
        raise TypeError("policy must be a LicenseGatePolicy")
    rows: list[ComponentDecision] = []
    for component in components:
        name, lic = _component_fields(component)
        try:
            decision, reason = evaluate_expression(lic, policy)
        except SpdxSyntaxError as exc:
            decision, reason = Decision.DENY, f"malformed license expression: {exc}"
        rows.append(ComponentDecision(name, lic, decision, reason))
    rows.sort(key=lambda d: (d.name, d.license))
    totals = {Decision.ALLOW: 0, Decision.REVIEW: 0, Decision.DENY: 0}
    for row in rows:
        totals[row.decision] += 1
    return PolicyReport(tuple(rows), totals)

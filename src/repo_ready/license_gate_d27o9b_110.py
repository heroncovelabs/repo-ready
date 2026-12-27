"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the usual SPDX
precedence (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expr     := and_expr ( "OR" and_expr )*
    and_expr := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" exception )?
    primary  := license-id | "(" expr ")"

Any syntax error, including an unknown operator, raises
:class:`SPDXSyntaxError` (fail-closed).

Policy evaluation decides every individual license first:

- ``deny``   if it is on the denylist, or on no list at all;
- ``review`` if it is on the copyleft review list;
- ``allow``  if it is on the allowlist.

When several lists name the same id, the denylist wins, then review.  For a
``X WITH Y`` leaf the whole string ``"X WITH Y"`` is looked up first; only if
no list names the whole does the base license ``X`` decide.  Then ``OR``
takes the best decision of its operands (allow > review > deny) and ``AND``
the worst (deny > review > allow).

Ids are matched case-insensitively.  A component whose license is missing or
malformed is denied with a reason, and the remaining components are still
judged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SPDXSyntaxError",
    "LicenseExpression",
    "LicenseRef",
    "WithExpression",
    "AndExpression",
    "OrExpression",
    "parse_spdx",
    "LicensePolicy",
    "Component",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_components",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, e.g. ``GPL-2.0-only``."""

    license_id: str

    def text(self) -> str:
        return self.license_id


@dataclass(frozen=True)
class WithExpression:
    """``license WITH exception``."""

    license_id: str
    exception: str

    def text(self) -> str:
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple["LicenseExpression", ...]

    def text(self) -> str:
        return " AND ".join(_wrap(o, self) for o in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple["LicenseExpression", ...]

    def text(self) -> str:
        return " OR ".join(_wrap(o, self) for o in self.operands)


LicenseExpression = Union[LicenseRef, WithExpression, AndExpression, OrExpression]


def _wrap(node: LicenseExpression, parent: LicenseExpression) -> str:
    if isinstance(node, OrExpression) and isinstance(parent, AndExpression):
        return f"({node.text()})"
    return node.text()


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------

_OPERATORS = {"AND", "OR", "WITH"}
_ID_EXTRA_CHARS = set("-.+:")


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Return ``(kind, value)`` tokens; kind is ``ID``, ``(``, ``)`` or ``OP``."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(("(", ch))
            i += 1
        elif ch == ")":
            tokens.append((")", ch))
            i += 1
        elif ch.isalnum() or ch in _ID_EXTRA_CHARS:
            start = i
            while i < n and (text[i].isalnum() or text[i] in _ID_EXTRA_CHARS):
                i += 1
            word = text[start:i]
            if word.upper() in _OPERATORS:
                tokens.append(("OP", word.upper()))
            else:
                tokens.append(("ID", word))
        else:
            raise SPDXSyntaxError(f"unexpected character {ch!r} at position {i}")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise SPDXSyntaxError(f"unexpected end of expression: {self.text!r}")
        self.pos += 1
        return tok

    def parse(self) -> LicenseExpression:
        if not self.tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._parse_or()
        tok = self._peek()
        if tok is not None:
            raise SPDXSyntaxError(self._describe_unexpected(tok))
        return node

    def _describe_unexpected(self, tok: tuple[str, str]) -> str:
        kind, value = tok
        if kind == "ID":
            return f"unknown operator or unexpected token {value!r} in {self.text!r}"
        if kind == "OP":
            return f"unexpected operator {value!r} in {self.text!r}"
        return f"unexpected {value!r} in {self.text!r}"

    def _parse_or(self) -> LicenseExpression:
        operands = [self._parse_and()]
        while self._is_op("OR"):
            self._next()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> LicenseExpression:
        operands = [self._parse_with()]
        while self._is_op("AND"):
            self._next()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> LicenseExpression:
        node = self._parse_primary()
        if self._is_op("WITH"):
            self._next()
            if not isinstance(node, LicenseRef):
                raise SPDXSyntaxError(
                    f"WITH must follow a license id, not a group: {self.text!r}"
                )
            kind, value = self._next()
            if kind != "ID":
                raise SPDXSyntaxError(
                    f"expected exception id after WITH, got {value!r} in {self.text!r}"
                )
            node = WithExpression(node.license_id, value)
        return node

    def _parse_primary(self) -> LicenseExpression:
        kind, value = self._next()
        if kind == "ID":
            return LicenseRef(value)
        if kind == "(":
            node = self._parse_or()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise SPDXSyntaxError(f"missing ')' in {self.text!r}")
            self._next()
            return node
        raise SPDXSyntaxError(
            f"expected license id or '(', got {value!r} in {self.text!r}"
        )

    def _is_op(self, name: str) -> bool:
        tok = self._peek()
        return tok is not None and tok[0] == "OP" and tok[1] == name


def parse_spdx(text: str) -> LicenseExpression:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input or unknown operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    if not text.strip():
        raise SPDXSyntaxError("empty license expression")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm_set(ids: Iterable[str] | None) -> frozenset[str]:
    if ids is None:
        return frozenset()
    result = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"invalid license id in policy list: {item!r}")
        result.add(item.strip().upper())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Ids (and ``X WITH Y`` strings) are matched case-insensitively.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm_set(self.allowed))
        object.__setattr__(self, "denied", _norm_set(self.denied))
        object.__setattr__(self, "review", _norm_set(self.review))

    def decide_id(self, key: str) -> str | None:
        """Decision for a single id/whole string, or ``None`` if no list names it."""
        k = key.upper()
        if k in self.denied:
            return DENY
        if k in self.review:
            return REVIEW
        if k in self.allowed:
            return ALLOW
        return None

    def decide_leaf(self, node: LicenseRef | WithExpression) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license leaf."""
        if isinstance(node, WithExpression):
            whole = node.text()
            decision = self.decide_id(whole)
            if decision is not None:
                return decision, f"'{whole}' listed as {decision}"
            base = self.decide_id(node.license_id)
            if base is None:
                return DENY, f"'{node.license_id}' is not on any policy list"
            return base, f"'{node.license_id}' listed as {base}"
        decision = self.decide_id(node.license_id)
        if decision is None:
            return DENY, f"'{node.license_id}' is not on any policy list"
        return decision, f"'{node.license_id}' listed as {decision}"


def _evaluate_node(node: LicenseExpression, policy: LicensePolicy) -> tuple[str, list[str]]:
    if isinstance(node, (LicenseRef, WithExpression)):
        decision, reason = policy.decide_leaf(node)
        return decision, [reason]
    results = [_evaluate_node(child, policy) for child in node.operands]
    reasons = [r for _, reasons in results for r in reasons]
    decisions = [d for d, _ in results]
    if isinstance(node, OrExpression):
        return max(decisions, key=_RANK.__getitem__), reasons
    return min(decisions, key=_RANK.__getitem__), reasons


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    """Return ``allow``, ``review`` or ``deny`` for an SPDX expression.

    Raises :class:`SPDXSyntaxError` if the expression is malformed.
    """
    decision, _ = _evaluate_node(parse_spdx(text), policy)
    return decision


# --------------------------------------------------------------------------
# Component inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (fail-closed)."""
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "components": [d.to_dict() for d in self.decisions],
        }


def _coerce_component(item: Component | Mapping) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(name=str(item.get("name", "")), license=item.get("license"))
    raise TypeError(f"unsupported component: {type(item).__name__}")


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    lic = component.license
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(component.name, None, DENY, ("license missing",))
    if not isinstance(lic, str):
        return ComponentDecision(
            component.name, repr(lic), DENY, ("license is not a string",)
        )
    try:
        node = parse_spdx(lic)
    except SPDXSyntaxError as exc:
        return ComponentDecision(component.name, lic, DENY, (f"malformed license: {exc}",))
    decision, reasons = _evaluate_node(node, policy)
    return ComponentDecision(component.name, lic, decision, tuple(reasons))


def evaluate_components(
    components: Sequence[Component | Mapping], policy: LicensePolicy
) -> GateReport:
    """Judge every component against the policy and return a report.

    A missing or malformed license denies only that component; the others
    are still evaluated.
    """
    return GateReport(
        tuple(_decide_component(_coerce_component(c), policy) for c in components)
    )

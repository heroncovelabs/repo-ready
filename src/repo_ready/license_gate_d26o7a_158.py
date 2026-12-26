"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression into a tree using a
recursive-descent parser with the grammar::

    expr       := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expr ")" | license_id

``AND`` binds tighter than ``OR``, parentheses group, and the operators are
upper case.  Malformed expressions raise :class:`LicenseExpressionError`; an
unrecognised operator word raises :class:`UnknownOperatorError`, a subclass of
it.  Nothing is ever guessed.

Each simple license is judged against a :class:`LicensePolicy` with one of
three decisions, ordered from least to most severe:

- ``allow``: listed on the allowlist only;
- ``review``: listed on the copyleft-review list;
- ``deny``: listed on the denylist, or on no list at all.

When several lists name a license the denylist wins, then review.  A
``LICENSE WITH EXCEPTION`` term is first looked up as a whole; if no list names
the whole, the base license alone decides.  Matching ignores case and
surrounding whitespace.

An ``OR`` takes the best (least severe) decision of its operands and an ``AND``
the worst (most severe).

:func:`evaluate_inventory` judges every component of a dependency inventory.
A component whose license is missing, not a string or malformed is denied with
a reason, and the remaining components are still judged.  The gate passes only
when every component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "UnknownOperatorError",
    "LicenseAnd",
    "LicenseOr",
    "LicenseWith",
    "LicenseRef",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Severity order: a higher index is more severe.
_SEVERITY: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_IDSTRING_RE = re.compile(r"^[A-Za-z0-9.+\-:]+$")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression (fail-closed)."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when an expression uses a word that is not a known operator."""


def _norm(text: str) -> str:
    """Return the canonical lookup key for an id or ``id WITH exception``."""
    return " ".join(text.split()).upper()


# ---------------------------------------------------------------------------
# Expression tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A simple license id, e.g. ``MIT``."""

    license_id: str

    def text(self) -> str:
        return self.license_id


@dataclass(frozen=True)
class LicenseWith:
    """A license with an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license_id: str
    exception_id: str

    def text(self) -> str:
        return f"{self.license_id} WITH {self.exception_id}"


@dataclass(frozen=True)
class LicenseAnd:
    """Conjunction of two or more operands."""

    operands: tuple["Node", ...]

    def text(self) -> str:
        return "(" + " AND ".join(op.text() for op in self.operands) + ")"


@dataclass(frozen=True)
class LicenseOr:
    """Disjunction of two or more operands."""

    operands: tuple["Node", ...]

    def text(self) -> str:
        return "(" + " OR ".join(op.text() for op in self.operands) + ")"


Node = Union[LicenseRef, LicenseWith, LicenseAnd, LicenseOr]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _tokenize(expression: str) -> list[str]:
    tokens = _TOKEN_RE.findall(expression)
    for token in tokens:
        if token in ("(", ")"):
            continue
        if token in _OPERATORS:
            continue
        if not _IDSTRING_RE.match(token):
            raise LicenseExpressionError(
                f"invalid character in license id {token!r}"
            )
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._source!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._fail("empty license expression")
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            if leftover == ")":
                raise self._fail("unbalanced ')'")
            if _IDSTRING_RE.match(leftover) and leftover not in _OPERATORS:
                raise UnknownOperatorError(
                    f"unknown operator {leftover!r} in {self._source!r}"
                )
            raise self._fail(f"unexpected token {leftover!r}")
        return node

    def _expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else LicenseOr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else LicenseAnd(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._advance()
            exception = self._peek()
            if exception is None or exception in _OPERATORS or exception in ("(", ")"):
                raise self._fail("WITH must be followed by an exception id")
            self._advance()
            if not isinstance(node, LicenseRef):
                raise self._fail("WITH applies to a single license id only")
            node = LicenseWith(node.license_id, exception)
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is None:
            raise self._fail("unexpected end of expression")
        if token == "(":
            self._advance()
            inner = self._expr()
            if self._peek() != ")":
                raise self._fail("missing ')'")
            self._advance()
            return inner
        if token in _OPERATORS or token == ")":
            raise self._fail(f"unexpected token {token!r}")
        self._advance()
        return LicenseRef(token)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises :class:`LicenseExpressionError` for any malformed input and
    :class:`UnknownOperatorError` for an unrecognised operator word.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, not {type(expression).__name__}"
        )
    tokens = _tokenize(expression)
    return _Parser(tokens, expression).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Entries may be simple ids (``"MIT"``) or whole ``id WITH exception`` terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(
            self,
            "copyleft_review",
            frozenset(_norm(x) for x in self.copyleft_review),
        )

    def decide(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for a single key, or ``None``."""
        k = _norm(key)
        if k in self.denied:
            return DENY, "denylist"
        if k in self.copyleft_review:
            return REVIEW, "copyleft review list"
        if k in self.allowed:
            return ALLOW, "allowlist"
        return None


def _judge_leaf(node: LicenseRef | LicenseWith, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for one simple license or exception term."""
    if isinstance(node, LicenseWith):
        whole = policy.decide(node.text())
        if whole is not None:
            decision, source = whole
            return decision, f"{node.text()} on {source}"
        base_id = node.license_id
    else:
        base_id = node.license_id

    base = policy.decide(base_id)
    if base is None:
        return DENY, f"{base_id} is on no policy list"
    decision, source = base
    return decision, f"{base_id} on {source}"


def _evaluate(node: Node, policy: LicensePolicy, leaves: list[str]) -> str:
    if isinstance(node, (LicenseRef, LicenseWith)):
        decision, reason = _judge_leaf(node, policy)
        leaves.append(f"{reason} -> {decision}")
        return decision
    results = [_evaluate(op, policy, leaves) for op in node.operands]
    if isinstance(node, LicenseOr):
        return min(results, key=_SEVERITY.__getitem__)
    return max(results, key=_SEVERITY.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for an SPDX expression.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    node = parse_expression(expression)
    leaves: list[str] = []
    decision = _evaluate(node, policy, leaves)
    return decision, "; ".join(leaves)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    license: str
    decision: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate result."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def _judge_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    raw_name = component.get("name")
    name = raw_name if isinstance(raw_name, str) else ""
    raw_license = component.get("license")

    if raw_license is None:
        return ComponentDecision(name, "", DENY, "missing license")
    if not isinstance(raw_license, str):
        return ComponentDecision(
            name, "", DENY, f"license must be a string, not {type(raw_license).__name__}"
        )
    if not raw_license.strip():
        return ComponentDecision(name, raw_license, DENY, "missing license")

    try:
        decision, reason = evaluate_expression(raw_license, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, raw_license, DENY, f"malformed license: {exc}")
    return ComponentDecision(name, raw_license, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Judge each component (``name`` and ``license`` keys) against ``policy``.

    Every component gets a decision, even when another one is malformed.
    """
    decisions = tuple(_judge_component(c, policy) for c in components)
    return GateReport(decisions)

"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions follow the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are uppercase
keywords; any other word where an operator belongs raises
:class:`UnknownOperatorError`, and every other malformed input raises
:class:`LicenseExpressionError`.  Parsing never guesses.

Policy evaluation is per license, then combined:

- A simple license is **denied** when it is on the denylist or on no list at
  all, **review** when it is on the review list and **allowed** when it is on
  the allowlist.  The denylist wins when several lists name it.
- A ``LICENSE WITH EXCEPTION`` pair is first looked up as a whole.  If a list
  names the whole pair, that list decides; otherwise the license alone decides
  (the exception does not change its decision).
- ``OR`` takes the best decision of its operands and ``AND`` the worst, with
  ``allow < review < deny``.

Identifiers and list entries match case-insensitively.  A component whose
license is missing, non-string or malformed is denied with a reason and the
remaining components are still judged.

The gate passes only when every component is allowed; review and denial both
fail it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "UnknownOperatorError",
    "LicenseNode",
    "License",
    "And",
    "Or",
    "parse_expression",
    "LicensePolicy",
    "Decision",
    "ComponentDecision",
    "LicenseGateReport",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_MAX_DEPTH = 64

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-_:]*\+?$")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX license expression or policy entry."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when a word appears where an operator (AND/OR/WITH) belongs."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    def key(self) -> str:
        """Normalised whole-pair key, e.g. ``GPL-2.0-ONLY WITH CLASSPATH-EXCEPTION-2.0``."""
        if self.exception is None:
            return _norm(self.id)
        return f"{_norm(self.id)} WITH {_norm(self.exception)}"


@dataclass(frozen=True)
class And:
    operands: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["LicenseNode", ...]


LicenseNode = Union[License, And, Or]


def _norm(text: str) -> str:
    return " ".join(text.split()).upper()


# ---------------------------------------------------------------------------
# Parser (recursive descent)
# ---------------------------------------------------------------------------


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expression)
    while i < n:
        ch = expression[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        else:
            j = i
            while j < n and not expression[j].isspace() and expression[j] not in "()":
                j += 1
            tokens.append(expression[i:j])
            i = j
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self.source = expression
        self.tokens = _tokenize(expression)
        self.pos = 0

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _advance(self) -> str:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def _fail(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self.source!r}")

    def parse(self) -> LicenseNode:
        if not self.tokens:
            raise self._fail("empty license expression")
        node = self._or_expr(0)
        token = self._peek()
        if token is not None:
            if token == ")":
                raise self._fail("unbalanced ')'")
            if token == "(":
                raise self._fail("missing operator before '('")
            # A word where an operator belongs, e.g. "MIT XOR Apache" or
            # "MIT and Apache" (operators are uppercase only).
            raise UnknownOperatorError(
                f"unknown operator {token!r} in {self.source!r}"
            )
        return node

    def _or_expr(self, depth: int) -> LicenseNode:
        operands = [self._and_expr(depth)]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr(depth))
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self, depth: int) -> LicenseNode:
        operands = [self._primary(depth)]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self, depth: int) -> LicenseNode:
        token = self._peek()
        if token is None:
            raise self._fail("expected a license identifier or '('")
        if token == "(":
            if depth + 1 > _MAX_DEPTH:
                raise self._fail("expression nested too deeply")
            self._advance()
            node = self._or_expr(depth + 1)
            if self._peek() != ")":
                raise self._fail("missing ')'")
            self._advance()
            return node
        if token == ")":
            raise self._fail("unexpected ')'")
        if token in _OPERATORS:
            raise self._fail(f"operator {token!r} without a left operand")
        license_id = self._identifier(self._advance())
        if self._peek() == "WITH":
            self._advance()
            following = self._peek()
            if following is None or following in ("(", ")") or following in _OPERATORS:
                raise self._fail("expected an exception identifier after 'WITH'")
            exception = self._identifier(self._advance(), what="exception")
            if self._peek() == "WITH":
                raise self._fail("'WITH' may only follow a single license")
            return License(license_id, exception)
        return License(license_id)

    def _identifier(self, token: str, what: str = "license") -> str:
        if token in _OPERATORS:
            raise self._fail(f"operator {token!r} where a {what} id belongs")
        if not _ID_RE.match(token):
            raise self._fail(f"invalid {what} identifier {token!r}")
        return token


def parse_expression(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` (or its subclass
    :class:`UnknownOperatorError`) for anything malformed.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _validate_entry(entry: str) -> str:
    if not isinstance(entry, str):
        raise LicenseExpressionError(
            f"policy entry must be a string, got {type(entry).__name__}"
        )
    words = entry.split()
    if len(words) == 3 and words[1].upper() == "WITH":
        # Policy pairs match case-insensitively, so accept any case of WITH here.
        entry = f"{words[0]} WITH {words[2]}"
    node = parse_expression(entry)
    if not isinstance(node, License):
        raise LicenseExpressionError(
            f"policy entry must be a single license or 'LICENSE WITH EXCEPTION', got {entry!r}"
        )
    return node.key()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries may be plain ids (``"MIT"``) or whole ``WITH`` pairs
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = getattr(self, name)
            normalised = frozenset(_validate_entry(v) for v in values)
            object.__setattr__(self, name, normalised)

    def lookup(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for a normalised key, or ``None``.

        The denylist is consulted first so it wins over the other lists.
        """
        if key in self.denied:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "copyleft-review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """Outcome of evaluating an expression: decision plus the deciding reason."""

    decision: str
    reason: str


def _evaluate_license(node: License, policy: LicensePolicy) -> Decision:
    if node.exception is not None:
        whole = policy.lookup(node.key())
        if whole is not None:
            decision, list_name = whole
            return Decision(
                decision,
                f"{node.key()} is on the {list_name}",
            )
    base = policy.lookup(_norm(node.id))
    if base is None:
        return Decision(DENY, f"{_norm(node.id)} is on no policy list")
    decision, list_name = base
    return Decision(decision, f"{_norm(node.id)} is on the {list_name}")


def _evaluate(node: LicenseNode, policy: LicensePolicy) -> Decision:
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        # OR: the best operand wins (lowest severity).
        return min(results, key=lambda d: _SEVERITY[d.decision])
    # AND: the worst operand wins (highest severity).
    return max(results, key=lambda d: _SEVERITY[d.decision])


def evaluate_expression(expression: str, policy: LicensePolicy) -> Decision:
    """Parse and evaluate one license expression against ``policy``.

    Raises :class:`LicenseExpressionError` for malformed expressions.
    """
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class Component:
    """A dependency with its declared license (string or other value)."""

    name: str
    license: Any = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class LicenseGateReport:
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(c.decision == ALLOW for c in self.components)

    def with_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self.with_decision(DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return self.with_decision(REVIEW)


def _judge_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    raw = component.license
    if raw is None:
        return ComponentDecision(component.name, raw, DENY, "license is missing")
    if not isinstance(raw, str):
        return ComponentDecision(
            component.name,
            raw,
            DENY,
            f"license is not a string ({type(raw).__name__})",
        )
    if not raw.strip():
        return ComponentDecision(component.name, raw, DENY, "license is missing")
    try:
        result = evaluate_expression(raw, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            component.name, raw, DENY, f"malformed license expression: {exc}"
        )
    return ComponentDecision(component.name, raw, result.decision, result.reason)


def _coerce(item: Any) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(name=str(item.get("name", "")), license=item.get("license"))
    raise TypeError(f"component must be a Component or mapping, got {type(item).__name__}")


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, Any]],
    policy: LicensePolicy,
) -> LicenseGateReport:
    """Judge every component; each gets its own decision and reason."""
    decisions = tuple(_judge_component(_coerce(c), policy) for c in components)
    return LicenseGateReport(decisions)

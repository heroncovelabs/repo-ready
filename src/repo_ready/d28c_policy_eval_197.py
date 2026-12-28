"""Ordered allow/deny policy evaluation with first-match trace explanations.

A rule table is an ordered sequence of :class:`Rule` objects. Each rule holds
:class:`Condition` objects that must all hold for the rule to match. Rules are
checked in order and the first matching rule decides the outcome; when none
matches, the table's default effect applies. :func:`evaluate_policy` returns a
:class:`Decision` that carries a trace entry for every rule that was examined,
so the outcome can be explained.

Attributes are a mapping from non-empty string names to scalar values: ``str``,
``int``, finite ``float``, ``bool`` or ``None``. Comparisons never convert
values, so ``True`` is not equal to ``1`` and ``"1"`` is not equal to ``1``.
Ordering operators require both sides to be numbers (not ``bool``) or both to
be strings.

Only the standard library is used. Malformed inputs raise ``TypeError`` when
the type is wrong and ``ValueError`` when the value is outside the accepted
domain. Missing attributes never raise; a condition on a missing attribute
simply does not hold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "EQ",
    "GE",
    "GT",
    "IN",
    "LE",
    "LT",
    "NE",
    "NOT_IN",
    "OPERATORS",
    "Condition",
    "Decision",
    "Rule",
    "TraceEntry",
    "evaluate_policy",
]

ALLOW = "allow"
DENY = "deny"
EFFECTS: frozenset[str] = frozenset({ALLOW, DENY})

EQ = "eq"
NE = "ne"
IN = "in"
NOT_IN = "not_in"
LT = "lt"
LE = "le"
GT = "gt"
GE = "ge"
OPERATORS: frozenset[str] = frozenset({EQ, NE, IN, NOT_IN, LT, LE, GT, GE})
_ORDERING_OPERATORS: frozenset[str] = frozenset({LT, LE, GT, GE})
_SET_OPERATORS: frozenset[str] = frozenset({IN, NOT_IN})

Effect = Literal["allow", "deny"]
Scalar = str | int | float | bool | None


def _check_scalar(value: object, where: str) -> None:
    """Accept only the scalar kinds policy comparisons understand."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} must be a finite float, got {value!r}")
        return
    raise TypeError(f"{where} must be str, int, float, bool or None, got {type(value).__name__}")


def _kind(value: Scalar) -> str:
    """Return the comparison kind of a scalar; kinds never compare equal."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "str"


def _same(left: Scalar, right: Scalar) -> bool:
    """Equality that never treats values of different kinds as equal."""
    return _kind(left) == _kind(right) and left == right


def _check_text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where} must be str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{where} must not be empty")
    return value


@dataclass(frozen=True)
class Condition:
    """One test of a resource attribute: ``attribute <operator> value``.

    ``in`` and ``not_in`` take a non-empty sequence of scalars (stored as a
    tuple). Ordering operators (``lt``, ``le``, ``gt``, ``ge``) take a number
    that is not ``bool``, or a string. ``eq`` and ``ne`` take any scalar.
    """

    attribute: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        _check_text(self.attribute, "condition attribute")
        if not isinstance(self.operator, str):
            raise TypeError(f"condition operator must be str, got {type(self.operator).__name__}")
        if self.operator not in OPERATORS:
            raise ValueError(f"unknown condition operator: {self.operator!r}")
        if self.operator in _SET_OPERATORS:
            if isinstance(self.value, (str, bytes, Mapping)) or not isinstance(
                self.value, (Sequence, frozenset, set)
            ):
                raise TypeError(f"{self.operator} value must be a list, tuple or frozenset")
            items = tuple(self.value)
            if not items:
                raise ValueError(f"{self.operator} value must not be empty")
            for item in items:
                _check_scalar(item, f"{self.operator} value item")
            object.__setattr__(self, "value", items)
        elif self.operator in _ORDERING_OPERATORS:
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float, str)):
                raise TypeError(f"{self.operator} value must be a number or a string")
            _check_scalar(self.value, f"{self.operator} value")
        else:
            _check_scalar(self.value, f"{self.operator} value")

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return ``(holds, reason)`` for this condition against ``attributes``."""
        if self.attribute not in attributes:
            return False, f"{self.attribute} is missing"
        actual = attributes[self.attribute]
        text = f"{self.attribute} {self.operator} {self.value!r}"
        if self.operator == EQ:
            holds = _same(actual, self.value)
        elif self.operator == NE:
            holds = not _same(actual, self.value)
        elif self.operator in _SET_OPERATORS:
            member = any(_same(actual, item) for item in self.value)
            holds = member if self.operator == IN else not member
        else:
            if _kind(actual) != _kind(self.value) or _kind(actual) not in ("number", "str"):
                raise ValueError(
                    f"attribute {self.attribute!r} value {actual!r} cannot be ordered "
                    f"against {self.value!r}"
                )
            holds = _ORDER_FUNCS[self.operator](actual, self.value)
        verdict = "holds" if holds else "does not hold"
        return holds, f"{text} {verdict} for {actual!r}"


_ORDER_FUNCS = {
    LT: lambda a, b: a < b,
    LE: lambda a, b: a <= b,
    GT: lambda a, b: a > b,
    GE: lambda a, b: a >= b,
}


@dataclass(frozen=True)
class Rule:
    """An allow or deny rule. All ``conditions`` must hold for it to match.

    A rule with no conditions matches every resource, which makes it a
    catch-all when placed last in a table.
    """

    rule_id: str
    effect: Effect
    conditions: tuple[Condition, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        _check_text(self.rule_id, "rule_id")
        if not isinstance(self.effect, str):
            raise TypeError(f"rule effect must be str, got {type(self.effect).__name__}")
        if self.effect not in EFFECTS:
            raise ValueError(f"rule effect must be 'allow' or 'deny', got {self.effect!r}")
        if isinstance(self.conditions, (str, bytes, Mapping)) or not isinstance(
            self.conditions, Sequence
        ):
            raise TypeError("rule conditions must be a list or tuple of Condition")
        conditions = tuple(self.conditions)
        for condition in conditions:
            if not isinstance(condition, Condition):
                raise TypeError(
                    f"rule conditions must hold Condition objects, got {type(condition).__name__}"
                )
        if not isinstance(self.description, str):
            raise TypeError(f"rule description must be str, got {type(self.description).__name__}")
        object.__setattr__(self, "conditions", conditions)

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return ``(matched, reason)``; reason names the first failing condition."""
        for condition in self.conditions:
            holds, reason = condition.check(attributes)
            if not holds:
                return False, reason
        return True, "all conditions hold"


@dataclass(frozen=True)
class TraceEntry:
    """Explanation for one rule examined during evaluation."""

    rule_id: str
    effect: Effect
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Outcome of a policy evaluation.

    ``matched_rule_id`` is ``None`` when the default effect applied. ``trace``
    holds one entry per rule examined, in table order, ending at the first match.
    """

    effect: Effect
    matched_rule_id: str | None
    trace: tuple[TraceEntry, ...] = field(default_factory=tuple)

    @property
    def used_default(self) -> bool:
        return self.matched_rule_id is None


def _validate_rules(rules: object) -> tuple[Rule, ...]:
    if isinstance(rules, (str, bytes, Mapping)) or not isinstance(rules, Sequence):
        raise TypeError("rules must be a list or tuple of Rule")
    table = tuple(rules)
    seen: set[str] = set()
    for rule in table:
        if not isinstance(rule, Rule):
            raise TypeError(f"rules must hold Rule objects, got {type(rule).__name__}")
        if rule.rule_id in seen:
            raise ValueError(f"duplicate rule_id: {rule.rule_id!r}")
        seen.add(rule.rule_id)
    return table


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise TypeError(f"attributes must be a mapping, got {type(attributes).__name__}")
    for name, value in attributes.items():
        _check_text(name, "attribute name")
        _check_scalar(value, f"attribute {name!r}")
    return attributes


def evaluate_policy(
    rules: Sequence[Rule],
    attributes: Mapping[str, Scalar],
    default_effect: Effect = DENY,
) -> Decision:
    """Evaluate ``rules`` in order against ``attributes`` and return a :class:`Decision`.

    The first rule whose conditions all hold decides the effect. If none
    matches, ``default_effect`` applies. Every rule examined is recorded in the
    trace. The whole input is validated before any rule is evaluated.
    """
    table = _validate_rules(rules)
    resource = _validate_attributes(attributes)
    if not isinstance(default_effect, str):
        raise TypeError(f"default_effect must be str, got {type(default_effect).__name__}")
    if default_effect not in EFFECTS:
        raise ValueError(f"default_effect must be 'allow' or 'deny', got {default_effect!r}")

    trace: list[TraceEntry] = []
    for rule in table:
        matched, reason = rule.check(resource)
        trace.append(TraceEntry(rule.rule_id, rule.effect, matched, reason))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default_effect, None, tuple(trace))

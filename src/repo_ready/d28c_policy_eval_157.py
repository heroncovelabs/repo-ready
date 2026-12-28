"""Evaluate ordered allow/deny rule tables against resource attributes.

A policy is an ordered tuple of :class:`Rule` objects.  Each rule has an
``effect`` (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition`
objects that must *all* hold for the rule to match; a rule without conditions
matches every resource.  :func:`evaluate` walks the rules in order and stops at
the first match, returning a :class:`Decision` whose ``trace`` explains every
rule that was examined up to and including the match.  When no rule matches,
the ``default_effect`` applies and ``matched_rule_id`` is ``None``.

Resources are mappings from attribute names (``str``) to scalar values
(``str``, ``int``, finite ``float``, ``bool`` or ``None``).

Condition operators
-------------------
``eq`` / ``ne``
    Equality with a scalar value.  ``ne`` is the negation of ``eq`` for a
    present attribute.
``in`` / ``not_in``
    Membership in a non-empty tuple, list or frozenset of scalar values.
``gt`` / ``ge`` / ``lt`` / ``le``
    Ordering of finite numbers (``int`` or ``float``, not ``bool``).

A condition on an attribute that is absent from the resource never matches,
for every operator.  Ordered operators applied to a present, non-numeric
attribute value raise :class:`TypeError`; a malformed value is never silently
treated as a mismatch.

Only the Python standard library is used.  Evaluation is deterministic: the
same rules and resource always produce an equal :class:`Decision`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Union

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "Decision",
    "Rule",
    "TraceEntry",
    "evaluate",
    "format_trace",
]

ALLOW: Final = "allow"
DENY: Final = "deny"
EFFECTS: Final = (ALLOW, DENY)

_EQUALITY_OPERATORS: Final = ("eq", "ne")
_MEMBERSHIP_OPERATORS: Final = ("in", "not_in")
_ORDERING_OPERATORS: Final = ("gt", "ge", "lt", "le")
OPERATORS: Final = _EQUALITY_OPERATORS + _MEMBERSHIP_OPERATORS + _ORDERING_OPERATORS

_OPERATOR_SYMBOLS: Final = {
    "eq": "==",
    "ne": "!=",
    "gt": ">",
    "ge": ">=",
    "lt": "<",
    "le": "<=",
}

Scalar = Union[str, int, float, bool, None]


def _check_scalar(name: str, value: object) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite float, got {value!r}")
        return
    raise TypeError(
        f"{name} must be a str, int, float, bool or None, got {type(value).__name__}"
    )


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Condition:
    """One attribute test, such as ``region in ("eu", "uk")``."""

    attribute: str
    operator: str
    value: object

    def __post_init__(self) -> None:
        if not isinstance(self.attribute, str) or not self.attribute:
            raise ValueError("Condition.attribute must be a non-empty str")
        if not isinstance(self.operator, str):
            raise TypeError(
                f"Condition.operator must be a str, got {type(self.operator).__name__}"
            )
        if self.operator not in OPERATORS:
            raise ValueError(
                f"Condition.operator must be one of {', '.join(OPERATORS)}, "
                f"got {self.operator!r}"
            )
        if self.operator in _MEMBERSHIP_OPERATORS:
            if not isinstance(self.value, (tuple, list, frozenset)):
                raise TypeError(
                    f"Condition.value for {self.operator!r} must be a tuple, list or "
                    f"frozenset, got {type(self.value).__name__}"
                )
            if not self.value:
                raise ValueError(f"Condition.value for {self.operator!r} must not be empty")
            for item in self.value:
                _check_scalar("Condition.value item", item)
            object.__setattr__(self, "value", tuple(self.value))
        elif self.operator in _ORDERING_OPERATORS:
            if not _is_number(self.value):
                raise TypeError(
                    f"Condition.value for {self.operator!r} must be an int or float, "
                    f"got {type(self.value).__name__}"
                )
            _check_scalar("Condition.value", self.value)
        else:
            _check_scalar("Condition.value", self.value)

    def describe(self) -> str:
        """Return a readable form such as ``region in ('eu', 'uk')``."""
        if self.operator in _MEMBERSHIP_OPERATORS:
            keyword = "in" if self.operator == "in" else "not in"
            return f"{self.attribute} {keyword} {self.value!r}"
        return f"{self.attribute} {_OPERATOR_SYMBOLS[self.operator]} {self.value!r}"

    def matches(self, resource: Mapping[str, Scalar]) -> bool:
        """Return whether this condition holds for ``resource``.

        Raises:
            TypeError: an ordered operator meets a non-numeric attribute value.
        """
        if self.attribute not in resource:
            return False
        actual = resource[self.attribute]
        if self.operator == "eq":
            return _same_scalar(actual, self.value)
        if self.operator == "ne":
            return not _same_scalar(actual, self.value)
        if self.operator == "in":
            return any(_same_scalar(actual, item) for item in self.value)
        if self.operator == "not_in":
            return not any(_same_scalar(actual, item) for item in self.value)
        if not _is_number(actual):
            raise TypeError(
                f"attribute {self.attribute!r} must be numeric for {self.operator!r}, "
                f"got {type(actual).__name__}"
            )
        if self.operator == "gt":
            return actual > self.value
        if self.operator == "ge":
            return actual >= self.value
        if self.operator == "lt":
            return actual < self.value
        return actual <= self.value


def _same_scalar(actual: object, expected: object) -> bool:
    # bool is an int subclass; keep True distinct from 1 and False from 0.
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    return actual == expected


@dataclass(frozen=True)
class Rule:
    """An allow or deny rule that applies when all of its conditions hold."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("Rule.rule_id must be a non-blank str")
        if not isinstance(self.effect, str):
            raise TypeError(f"Rule.effect must be a str, got {type(self.effect).__name__}")
        if self.effect not in EFFECTS:
            raise ValueError(f"Rule.effect must be 'allow' or 'deny', got {self.effect!r}")
        if not isinstance(self.conditions, (tuple, list)):
            raise TypeError(
                f"Rule.conditions must be a tuple or list, got {type(self.conditions).__name__}"
            )
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise TypeError(
                    f"Rule.conditions items must be Condition, got {type(condition).__name__}"
                )
        object.__setattr__(self, "conditions", tuple(self.conditions))

    def describe(self) -> str:
        """Return a readable summary of the rule's conditions."""
        if not self.conditions:
            return "always"
        return " and ".join(condition.describe() for condition in self.conditions)


@dataclass(frozen=True)
class TraceEntry:
    """The outcome of examining one rule during evaluation."""

    index: int
    rule_id: str
    effect: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The result of evaluating a policy against one resource.

    ``trace`` holds one entry per rule examined, in rule order, ending at the
    matching rule when there is one.  ``matched_rule_id`` is ``None`` when the
    default effect applied.
    """

    effect: str
    matched_rule_id: str | None
    used_default: bool
    trace: tuple[TraceEntry, ...]


def _validate_effect(name: str, effect: object) -> None:
    if not isinstance(effect, str):
        raise TypeError(f"{name} must be a str, got {type(effect).__name__}")
    if effect not in EFFECTS:
        raise ValueError(f"{name} must be 'allow' or 'deny', got {effect!r}")


def _validate_rules(rules: object) -> tuple[Rule, ...]:
    if not isinstance(rules, (tuple, list)):
        raise TypeError(f"rules must be a tuple or list, got {type(rules).__name__}")
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError(f"rules items must be Rule, got {type(rule).__name__}")
        if rule.rule_id in seen:
            raise ValueError(f"duplicate rule_id {rule.rule_id!r}")
        seen.add(rule.rule_id)
    return tuple(rules)


def _validate_resource(resource: object) -> Mapping[str, Scalar]:
    if not isinstance(resource, Mapping):
        raise TypeError(f"resource must be a Mapping, got {type(resource).__name__}")
    for key, value in resource.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"resource attribute names must be non-empty str, got {key!r}")
        _check_scalar(f"resource[{key!r}]", value)
    return resource


def evaluate(
    rules: object,
    resource: object,
    default_effect: object = DENY,
) -> Decision:
    """Return the decision of the first rule that matches ``resource``.

    Args:
        rules: ordered tuple or list of :class:`Rule`; may be empty.
        resource: mapping of attribute names to scalar values; may be empty.
        default_effect: effect applied when no rule matches; ``"deny"`` by default.

    Raises:
        TypeError: wrong type for any argument, rule, condition or attribute.
        ValueError: duplicate rule ids, an unknown effect, or a non-finite float.
    """
    checked_rules = _validate_rules(rules)
    checked_resource = _validate_resource(resource)
    _validate_effect("default_effect", default_effect)

    trace: list[TraceEntry] = []
    for index, rule in enumerate(checked_rules):
        failed: Condition | None = None
        for condition in rule.conditions:
            if not condition.matches(checked_resource):
                failed = condition
                break
        if failed is None:
            trace.append(
                TraceEntry(
                    index=index,
                    rule_id=rule.rule_id,
                    effect=rule.effect,
                    matched=True,
                    reason=f"matched: {rule.describe()}",
                )
            )
            return Decision(
                effect=rule.effect,
                matched_rule_id=rule.rule_id,
                used_default=False,
                trace=tuple(trace),
            )
        if failed.attribute not in checked_resource:
            reason = f"skipped: attribute {failed.attribute!r} is missing"
        else:
            reason = f"skipped: {failed.describe()} is false"
        trace.append(
            TraceEntry(
                index=index,
                rule_id=rule.rule_id,
                effect=rule.effect,
                matched=False,
                reason=reason,
            )
        )
    return Decision(
        effect=default_effect,  # type: ignore[arg-type]  # validated above
        matched_rule_id=None,
        used_default=True,
        trace=tuple(trace),
    )


def format_trace(decision: object) -> tuple[str, ...]:
    """Return one human-readable line per trace entry, followed by the outcome."""
    if not isinstance(decision, Decision):
        raise TypeError(f"decision must be a Decision, got {type(decision).__name__}")
    lines = [
        f"{entry.index}: {entry.rule_id} ({entry.effect}) {entry.reason}"
        for entry in decision.trace
    ]
    if decision.used_default:
        lines.append(f"default: {decision.effect}")
    else:
        lines.append(f"result: {decision.effect} by {decision.matched_rule_id}")
    return tuple(lines)

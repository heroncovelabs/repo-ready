"""Evaluate ordered allow/deny rule tables against resource attributes.

A rule table is an ordered sequence of :class:`Rule` objects.  Each rule has
an ``effect`` (``"allow"`` or ``"deny"``), a tuple of :class:`Condition`
objects that must all hold (an empty tuple matches everything), and an
optional ``name`` used in explanations.  Evaluation is first-match: rules are
tried in order and the first rule whose conditions all hold decides the
outcome.  When no rule matches, the ``default`` effect applies.

A :class:`Condition` compares one resource attribute with one value using an
operator from :data:`OPERATORS`:

- ``eq`` / ``ne``: equality or inequality of scalar values;
- ``in`` / ``not_in``: membership of a scalar in a non-empty tuple of values;
- ``lt`` / ``le`` / ``gt`` / ``ge``: ordering of numbers (booleans excluded);
- ``contains``: the attribute is a string or sequence that contains the value.

A missing attribute never satisfies a condition, except that ``ne`` and
``not_in`` treat it as "not equal" and therefore hold.

:func:`evaluate` returns an :class:`Evaluation` that includes a deterministic
:class:`TraceStep` for every rule examined up to and including the decisive
one, so the explanation can be rendered without re-running the rules.
Malformed rules, conditions or attributes raise :class:`PolicyEvalError`.
Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "Evaluation",
    "PolicyEvalError",
    "Rule",
    "TraceStep",
    "evaluate",
    "explain",
    "make_rule",
]

ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)

_EQ = "eq"
_NE = "ne"
_IN = "in"
_NOT_IN = "not_in"
_LT = "lt"
_LE = "le"
_GT = "gt"
_GE = "ge"
_CONTAINS = "contains"
OPERATORS = (_EQ, _NE, _IN, _NOT_IN, _LT, _LE, _GT, _GE, _CONTAINS)
_ORDERING = (_LT, _LE, _GT, _GE)
_MEMBERSHIP = (_IN, _NOT_IN)


class PolicyEvalError(ValueError):
    """Raised when a rule, condition, attribute or request is malformed."""


@dataclass(frozen=True)
class Condition:
    """One attribute test: ``attribute operator value``."""

    attribute: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        if not isinstance(self.attribute, str) or not self.attribute.strip():
            raise PolicyEvalError("condition attribute must be a non-empty string")
        if self.operator not in OPERATORS:
            raise PolicyEvalError(
                f"unknown operator {self.operator!r}; expected one of {', '.join(OPERATORS)}"
            )
        if self.operator in _MEMBERSHIP:
            if not isinstance(self.value, tuple) or not self.value:
                raise PolicyEvalError(f"operator {self.operator!r} needs a non-empty tuple")
            for item in self.value:
                _check_scalar(item, f"{self.operator!r} value")
        elif self.operator in _ORDERING:
            if not _is_number(self.value):
                raise PolicyEvalError(f"operator {self.operator!r} needs a finite number")
        elif self.operator == _CONTAINS:
            _check_scalar(self.value, "'contains' value")
        else:
            _check_scalar(self.value, f"{self.operator!r} value")

    def matches(self, attributes: Mapping[str, Any]) -> bool:
        """Return whether ``attributes`` satisfies this condition."""
        if self.attribute not in attributes:
            return self.operator == _NE or self.operator == _NOT_IN
        actual = attributes[self.attribute]
        if self.operator == _EQ:
            return _same(actual, self.value)
        if self.operator == _NE:
            return not _same(actual, self.value)
        if self.operator == _IN:
            return any(_same(actual, item) for item in self.value)
        if self.operator == _NOT_IN:
            return not any(_same(actual, item) for item in self.value)
        if self.operator == _CONTAINS:
            return _contains(actual, self.value)
        if not _is_number(actual):
            return False
        if self.operator == _LT:
            return actual < self.value
        if self.operator == _LE:
            return actual <= self.value
        if self.operator == _GT:
            return actual > self.value
        return actual >= self.value

    def describe(self) -> str:
        """Return a short human-readable form of this condition."""
        return f"{self.attribute} {self.operator} {self.value!r}"


@dataclass(frozen=True)
class Rule:
    """An allow or deny rule; it matches when every condition holds."""

    effect: str
    conditions: tuple[Condition, ...] = ()
    name: str = ""

    def __post_init__(self) -> None:
        if self.effect not in EFFECTS:
            raise PolicyEvalError(f"effect must be 'allow' or 'deny', not {self.effect!r}")
        if not isinstance(self.conditions, tuple):
            raise PolicyEvalError("rule conditions must be a tuple of Condition objects")
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise PolicyEvalError("rule conditions must be Condition objects")
        if not isinstance(self.name, str):
            raise PolicyEvalError("rule name must be a string")

    def matches(self, attributes: Mapping[str, Any]) -> bool:
        """Return whether all conditions hold for ``attributes``."""
        return all(condition.matches(attributes) for condition in self.conditions)


@dataclass(frozen=True)
class TraceStep:
    """The outcome of examining one rule during evaluation."""

    index: int
    rule_name: str
    effect: str
    matched: bool


@dataclass(frozen=True)
class Evaluation:
    """The decision for one resource, with the trace that produced it."""

    effect: str
    rule_index: int | None
    rule_name: str
    used_default: bool
    trace: tuple[TraceStep, ...] = field(default=())


def make_rule(effect: str, conditions: Iterable[Condition] = (), name: str = "") -> Rule:
    """Build a :class:`Rule`, accepting any iterable of conditions."""
    if isinstance(conditions, (str, bytes, Mapping)):
        raise PolicyEvalError("conditions must be an iterable of Condition objects")
    try:
        items = tuple(conditions)
    except TypeError:
        raise PolicyEvalError("conditions must be an iterable of Condition objects") from None
    return Rule(effect=effect, conditions=items, name=name)


def evaluate(
    rules: Iterable[Rule],
    attributes: Mapping[str, Any],
    default: str = DENY,
) -> Evaluation:
    """Return the first-match decision of ``rules`` for ``attributes``.

    ``default`` applies when no rule matches and must be ``"allow"`` or
    ``"deny"``.  The trace lists each rule examined in order and stops at the
    decisive rule.
    """
    if default not in EFFECTS:
        raise PolicyEvalError(f"default must be 'allow' or 'deny', not {default!r}")
    if not isinstance(attributes, Mapping):
        raise PolicyEvalError("attributes must be a mapping")
    for key in attributes:
        if not isinstance(key, str) or not key.strip():
            raise PolicyEvalError("attribute names must be non-empty strings")

    trace: list[TraceStep] = []
    for index, rule in enumerate(_checked_rules(rules)):
        matched = rule.matches(attributes)
        trace.append(
            TraceStep(
                index=index,
                rule_name=rule.name,
                effect=rule.effect,
                matched=matched,
            )
        )
        if matched:
            return Evaluation(
                effect=rule.effect,
                rule_index=index,
                rule_name=rule.name,
                used_default=False,
                trace=tuple(trace),
            )
    return Evaluation(
        effect=default,
        rule_index=None,
        rule_name="",
        used_default=True,
        trace=tuple(trace),
    )


def explain(evaluation: Evaluation) -> str:
    """Render ``evaluation`` as a deterministic multi-line explanation."""
    lines = []
    for step in evaluation.trace:
        label = step.rule_name or f"rule {step.index}"
        verdict = "matched" if step.matched else "did not match"
        lines.append(f"{label} ({step.effect}): {verdict}")
    if evaluation.used_default:
        lines.append(f"no rule matched; default {evaluation.effect}")
    else:
        label = evaluation.rule_name or f"rule {evaluation.rule_index}"
        lines.append(f"decision {evaluation.effect} by {label}")
    return "\n".join(lines)


def _checked_rules(rules: Iterable[Rule]) -> tuple[Rule, ...]:
    if isinstance(rules, (str, bytes, Mapping)):
        raise PolicyEvalError("rules must be an iterable of Rule objects")
    try:
        items = tuple(rules)
    except TypeError:
        raise PolicyEvalError("rules must be an iterable of Rule objects") from None
    for rule in items:
        if not isinstance(rule, Rule):
            raise PolicyEvalError("rules must be Rule objects")
    return items


def _check_scalar(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyEvalError(f"{label} must be finite")
        return
    raise PolicyEvalError(f"{label} must be a string, number, boolean or null")


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    return actual == expected


def _contains(actual: Any, value: Any) -> bool:
    if isinstance(actual, str):
        return isinstance(value, str) and value in actual
    if isinstance(actual, (list, tuple, set, frozenset)):
        return any(_same(item, value) for item in actual)
    return False

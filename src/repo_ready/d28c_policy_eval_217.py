"""Ordered allow/deny policy evaluation with first-match trace explanations.

A policy is an ordered tuple of :class:`Rule` objects.  Each rule has an
effect (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition` objects
that must all hold for the rule to match.  :func:`evaluate_policy` walks the
rules in order, stops at the first rule whose conditions all match, and
returns a :class:`PolicyDecision` whose ``trace`` lists every rule that was
examined, in order.  When no rule matches, ``default_effect`` applies.

Resource attributes are a mapping from non-empty string names to scalar
values: ``str``, ``bool``, ``int`` or finite ``float``.  Every attribute is
validated before any rule is evaluated, so a malformed entry is reported even
if no rule refers to it.

Comparison rules:

- ``eq`` / ``ne`` never raise on a type mismatch; values of different kinds
  are simply unequal.
- ``in`` / ``not_in`` test membership and likewise never raise on mismatch.
- ``lt`` / ``le`` / ``gt`` / ``ge`` need both sides to be numbers (``int`` or
  ``float``) or both strings; any other combination raises
  :class:`PolicyEvalError`.
- ``present`` / ``absent`` test whether the attribute exists.

Invalid input of any kind raises :class:`PolicyEvalError`, a ``ValueError``
subclass.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, Union

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "OPERATORS",
    "AttributeValue",
    "Condition",
    "ConditionTrace",
    "PolicyDecision",
    "PolicyEvalError",
    "Rule",
    "TraceStep",
    "evaluate_policy",
    "explain_decision",
]

ALLOW: Final = "allow"
DENY: Final = "deny"
EFFECTS: Final = (ALLOW, DENY)

OPERATORS: Final = (
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "in",
    "not_in",
    "present",
    "absent",
)
_ORDERING_OPERATORS: Final = ("lt", "le", "gt", "ge")
_MEMBERSHIP_OPERATORS: Final = ("in", "not_in")
_EXISTENCE_OPERATORS: Final = ("present", "absent")

AttributeValue = Union[str, bool, int, float]
Effect = Literal["allow", "deny"]


class PolicyEvalError(ValueError):
    """Raised for any invalid rule, condition, attribute or argument."""


def _check_scalar(value: object, where: str) -> AttributeValue:
    """Return ``value`` if it is a supported scalar, else raise."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyEvalError(f"{where} must be a finite float, got {value!r}")
        return value
    raise PolicyEvalError(
        f"{where} must be a str, bool, int or finite float, got {type(value).__name__}"
    )


def _kind(value: AttributeValue) -> str:
    """Classify a validated scalar as ``bool``, ``number`` or ``string``."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    return "number"


def _check_name(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise PolicyEvalError(f"{where} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise PolicyEvalError(f"{where} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Condition:
    """One test of a single attribute.

    ``value`` is required for every operator except ``present`` and
    ``absent``, where it must be ``None``.  ``in`` and ``not_in`` take a
    non-empty list or tuple of scalars, stored as a tuple.
    """

    attribute: str
    operator: str
    value: object = None

    def __post_init__(self) -> None:
        _check_name(self.attribute, "Condition.attribute")
        if not isinstance(self.operator, str) or self.operator not in OPERATORS:
            raise PolicyEvalError(
                f"Condition.operator must be one of {', '.join(OPERATORS)}, "
                f"got {self.operator!r}"
            )
        op = self.operator
        if op in _EXISTENCE_OPERATORS:
            if self.value is not None:
                raise PolicyEvalError(f"Condition.value must be None for operator {op!r}")
            return
        if op in _MEMBERSHIP_OPERATORS:
            if not isinstance(self.value, (list, tuple)):
                raise PolicyEvalError(f"Condition.value for {op!r} must be a list or tuple")
            if not self.value:
                raise PolicyEvalError(f"Condition.value for {op!r} must not be empty")
            items = tuple(
                _check_scalar(item, f"Condition.value[{index}]")
                for index, item in enumerate(self.value)
            )
            kinds = {_kind(item) for item in items}
            if len(kinds) > 1:
                raise PolicyEvalError(f"Condition.value for {op!r} mixes value kinds")
            object.__setattr__(self, "value", items)
            return
        value = _check_scalar(self.value, "Condition.value")
        if op in _ORDERING_OPERATORS and _kind(value) not in ("number", "string"):
            raise PolicyEvalError(f"Condition.value for {op!r} must be a number or string")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True)
class Rule:
    """A named allow or deny rule.

    All ``conditions`` must match for the rule to match.  A rule with no
    conditions matches every resource.
    """

    name: str
    effect: Effect
    conditions: tuple[Condition, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _check_name(self.name, "Rule.name")
        if not isinstance(self.effect, str) or self.effect not in EFFECTS:
            raise PolicyEvalError(
                f"Rule.effect must be 'allow' or 'deny', got {self.effect!r}"
            )
        if not isinstance(self.conditions, (list, tuple)):
            raise PolicyEvalError("Rule.conditions must be a list or tuple")
        for index, condition in enumerate(self.conditions):
            if not isinstance(condition, Condition):
                raise PolicyEvalError(
                    f"Rule.conditions[{index}] must be a Condition, "
                    f"got {type(condition).__name__}"
                )
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class ConditionTrace:
    """Outcome of one condition for one attribute snapshot."""

    attribute: str
    operator: str
    matched: bool


@dataclass(frozen=True)
class TraceStep:
    """Outcome of one examined rule.  ``matched`` is True when all its conditions held."""

    index: int
    rule_name: str
    effect: str
    matched: bool
    conditions: tuple[ConditionTrace, ...]


@dataclass(frozen=True)
class PolicyDecision:
    """Result of :func:`evaluate_policy`.

    ``trace`` holds one step per examined rule, in table order, ending with
    the matching rule when there is one.  ``matched_rule`` is ``None`` when the
    default effect applied.
    """

    effect: str
    matched_rule: str | None
    default_applied: bool
    trace: tuple[TraceStep, ...]


def _validate_attributes(attributes: object) -> Mapping[str, AttributeValue]:
    if not isinstance(attributes, Mapping):
        raise PolicyEvalError(
            f"attributes must be a mapping, got {type(attributes).__name__}"
        )
    for key, value in attributes.items():
        _check_name(key, "attribute name")
        _check_scalar(value, f"attribute {key!r}")
    return attributes


def _evaluate_condition(
    condition: Condition, attributes: Mapping[str, AttributeValue]
) -> bool:
    op = condition.operator
    present = condition.attribute in attributes
    if op == "present":
        return present
    if op == "absent":
        return not present
    if not present:
        return False
    actual = attributes[condition.attribute]
    expected = condition.value
    if op == "eq":
        return _kind(actual) == _kind(expected) and actual == expected
    if op == "ne":
        return not (_kind(actual) == _kind(expected) and actual == expected)
    if op in _MEMBERSHIP_OPERATORS:
        found = any(
            _kind(actual) == _kind(item) and actual == item
            for item in expected  # type: ignore[union-attr]
        )
        return found if op == "in" else not found
    # Ordering operators.
    if _kind(actual) != _kind(expected) or _kind(actual) == "bool":
        raise PolicyEvalError(
            f"attribute {condition.attribute!r} ({type(actual).__name__}) cannot be "
            f"compared with {op!r} against {type(expected).__name__}"
        )
    if op == "lt":
        return actual < expected  # type: ignore[operator]
    if op == "le":
        return actual <= expected  # type: ignore[operator]
    if op == "gt":
        return actual > expected  # type: ignore[operator]
    return actual >= expected  # type: ignore[operator]


def evaluate_policy(
    rules: Sequence[Rule],
    attributes: Mapping[str, AttributeValue],
    default_effect: str = DENY,
) -> PolicyDecision:
    """Return the effect of the first rule whose conditions all match.

    ``rules`` is an ordered sequence of :class:`Rule` with unique names; an
    empty sequence is allowed and yields ``default_effect``.  ``attributes``
    is validated in full before any rule runs.  Raises
    :class:`PolicyEvalError` for invalid arguments or incomparable values.
    """
    if not isinstance(default_effect, str) or default_effect not in EFFECTS:
        raise PolicyEvalError(
            f"default_effect must be 'allow' or 'deny', got {default_effect!r}"
        )
    if not isinstance(rules, (list, tuple)):
        raise PolicyEvalError(f"rules must be a list or tuple, got {type(rules).__name__}")
    seen: set[str] = set()
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise PolicyEvalError(
                f"rules[{index}] must be a Rule, got {type(rule).__name__}"
            )
        if rule.name in seen:
            raise PolicyEvalError(f"duplicate rule name {rule.name!r}")
        seen.add(rule.name)
    snapshot = _validate_attributes(attributes)

    trace: list[TraceStep] = []
    for index, rule in enumerate(rules):
        condition_traces = tuple(
            ConditionTrace(
                attribute=condition.attribute,
                operator=condition.operator,
                matched=_evaluate_condition(condition, snapshot),
            )
            for condition in rule.conditions
        )
        matched = all(item.matched for item in condition_traces)
        trace.append(
            TraceStep(
                index=index,
                rule_name=rule.name,
                effect=rule.effect,
                matched=matched,
                conditions=condition_traces,
            )
        )
        if matched:
            return PolicyDecision(
                effect=rule.effect,
                matched_rule=rule.name,
                default_applied=False,
                trace=tuple(trace),
            )
    return PolicyDecision(
        effect=default_effect,
        matched_rule=None,
        default_applied=True,
        trace=tuple(trace),
    )


def explain_decision(decision: PolicyDecision) -> str:
    """Return a deterministic multi-line explanation of ``decision``."""
    if not isinstance(decision, PolicyDecision):
        raise PolicyEvalError(
            f"decision must be a PolicyDecision, got {type(decision).__name__}"
        )
    lines: list[str] = []
    for step in decision.trace:
        verdict = "MATCH" if step.matched else "skip"
        lines.append(
            f"[{step.index}] {verdict} rule {step.rule_name!r} ({step.effect})"
        )
        for item in step.conditions:
            outcome = "ok" if item.matched else "failed"
            lines.append(f"    - {item.attribute} {item.operator}: {outcome}")
    if decision.default_applied:
        lines.append(f"no rule matched; default applies: {decision.effect}")
    else:
        lines.append(f"decision: {decision.effect} by rule {decision.matched_rule!r}")
    return "\n".join(lines)

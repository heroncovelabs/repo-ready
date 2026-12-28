"""Ordered allow/deny policy evaluation with first-match trace explanations.

A policy is an ordered table of :class:`Rule` objects.  Each rule has an
effect (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition` objects
that must all hold (logical AND).  A rule with no conditions matches every
resource.  :func:`evaluate_policy` walks the table in order and stops at the
first matching rule; if none matches, ``default_effect`` applies.

The returned :class:`PolicyDecision` carries a trace: one :class:`TraceEntry`
per rule examined, in table order, ending with the matching rule when there
is one.  Each non-matching entry lists why each failed condition failed.

Rules:

- A resource attribute that is absent makes its condition fail (no error).
- An attribute whose value is not a supported scalar, or whose type differs
  from the condition value's type, is a malformed record and raises
  :class:`PolicyEvalError`.  Supported scalars are ``str``, ``bool``,
  ``int`` and finite ``float``.  ``bool`` is never treated as a number.
- Ordering operators (``lt``, ``le``, ``gt``, ``ge``) reject boolean operands.
- Malformed rules or tables raise :class:`PolicyEvalError` when built or
  evaluated.  Every condition of every rule is checked (no short-circuit), so
  a malformed record is reported wherever it sits in the table.  The trace
  stops at the first matching rule.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "PolicyDecision",
    "PolicyEvalError",
    "Rule",
    "Scalar",
    "TraceEntry",
    "evaluate_policy",
]

EFFECTS: frozenset[str] = frozenset({"allow", "deny"})
OPERATORS: frozenset[str] = frozenset({"eq", "ne", "in", "not_in", "lt", "le", "gt", "ge"})
_MEMBERSHIP_OPERATORS: frozenset[str] = frozenset({"in", "not_in"})
_ORDERING_OPERATORS: frozenset[str] = frozenset({"lt", "le", "gt", "ge"})
_SYMBOLS: dict[str, str] = {
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}

Scalar = Union[str, bool, int, float]


class PolicyEvalError(ValueError):
    """Raised for malformed rules, conditions, tables, or resources."""


def _kind(value: Any, what: str) -> str:
    """Return the comparison kind of a supported scalar, else raise."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "number"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyEvalError(f"{what} must be a finite float, got {value!r}")
        return "number"
    raise PolicyEvalError(
        f"{what} must be str, bool, int or float, got {type(value).__name__}"
    )


def _validate_name(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise PolicyEvalError(f"{what} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise PolicyEvalError(f"{what} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Condition:
    """One test of a resource attribute.

    ``operator`` is one of :data:`OPERATORS`.  For ``in`` and ``not_in`` the
    ``value`` is a non-empty list, tuple, set or frozenset of scalars of one
    kind; it is stored as a sorted tuple.  For the other operators ``value``
    is a single scalar (ordering operators reject ``bool``).
    """

    attribute: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        _validate_name(self.attribute, "condition attribute")
        if not isinstance(self.operator, str) or self.operator not in OPERATORS:
            raise PolicyEvalError(
                f"condition operator must be one of {sorted(OPERATORS)}, got {self.operator!r}"
            )
        if self.operator in _MEMBERSHIP_OPERATORS:
            if not isinstance(self.value, (list, tuple, set, frozenset)):
                raise PolicyEvalError(
                    f"{self.operator} value must be a list, tuple, set or frozenset, "
                    f"got {type(self.value).__name__}"
                )
            if len(self.value) == 0:
                raise PolicyEvalError(f"{self.operator} value must not be empty")
            kinds = {_kind(item, "membership value") for item in self.value}
            if len(kinds) != 1:
                raise PolicyEvalError(f"{self.operator} values must share one type")
            ordered = tuple(sorted(self.value, key=_sort_key))
            object.__setattr__(self, "value", ordered)
        else:
            kind = _kind(self.value, "condition value")
            if self.operator in _ORDERING_OPERATORS and kind == "bool":
                raise PolicyEvalError(f"{self.operator} does not accept a bool value")

    def describe(self) -> str:
        """Return a human-readable form such as ``priority > 3``."""
        if self.operator in _MEMBERSHIP_OPERATORS:
            word = "in" if self.operator == "in" else "not in"
            items = ", ".join(repr(item) for item in self.value)
            return f"{self.attribute} {word} [{items}]"
        return f"{self.attribute} {_SYMBOLS[self.operator]} {self.value!r}"


def _sort_key(value: Scalar) -> tuple[int, Any]:
    kind = _kind(value, "value")
    rank = {"bool": 0, "number": 1, "string": 2}[kind]
    return (rank, value)


@dataclass(frozen=True)
class Rule:
    """A named allow or deny rule.  All conditions must hold to match."""

    name: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name, "rule name")
        if not isinstance(self.effect, str) or self.effect not in EFFECTS:
            raise PolicyEvalError(
                f"rule effect must be one of {sorted(EFFECTS)}, got {self.effect!r}"
            )
        if not isinstance(self.conditions, (list, tuple)):
            raise PolicyEvalError(
                f"rule conditions must be a list or tuple, got {type(self.conditions).__name__}"
            )
        for item in self.conditions:
            if not isinstance(item, Condition):
                raise PolicyEvalError(
                    f"rule conditions must hold Condition objects, got {type(item).__name__}"
                )
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class TraceEntry:
    """How one rule fared against the resource.

    ``failures`` holds one message per failed condition, in condition order;
    it is empty when the rule matched.
    """

    rule_name: str
    matched: bool
    failures: tuple[str, ...]


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of :func:`evaluate_policy`.

    ``matched_rule`` is the name of the first matching rule, or ``None`` when
    the default effect applied.  ``trace`` covers the rules examined, in table
    order.
    """

    effect: str
    matched_rule: str | None
    used_default: bool
    trace: tuple[TraceEntry, ...]


def _check_resource(resource: Any) -> Mapping[str, Scalar]:
    if not isinstance(resource, Mapping):
        raise PolicyEvalError(f"resource must be a mapping, got {type(resource).__name__}")
    for key, value in resource.items():
        _validate_name(key, "resource attribute name")
        _kind(value, f"resource attribute {key!r}")
    return resource


def _check_condition(condition: Condition, resource: Mapping[str, Scalar]) -> str | None:
    """Return a failure message, or None when the condition holds."""
    if condition.attribute not in resource:
        return f"{condition.attribute}: attribute missing"
    actual = resource[condition.attribute]
    if condition.operator in _MEMBERSHIP_OPERATORS:
        expected_kind = _kind(condition.value[0], "membership value")
        actual_kind = _kind(actual, f"resource attribute {condition.attribute!r}")
        if actual_kind != expected_kind:
            raise PolicyEvalError(
                f"resource attribute {condition.attribute!r} is {actual_kind}, "
                f"condition expects {expected_kind}"
            )
        present = actual in condition.value
        holds = present if condition.operator == "in" else not present
    else:
        expected_kind = _kind(condition.value, "condition value")
        actual_kind = _kind(actual, f"resource attribute {condition.attribute!r}")
        if actual_kind != expected_kind:
            raise PolicyEvalError(
                f"resource attribute {condition.attribute!r} is {actual_kind}, "
                f"condition expects {expected_kind}"
            )
        op = condition.operator
        if op == "eq":
            holds = actual == condition.value
        elif op == "ne":
            holds = actual != condition.value
        elif op == "lt":
            holds = actual < condition.value
        elif op == "le":
            holds = actual <= condition.value
        elif op == "gt":
            holds = actual > condition.value
        else:
            holds = actual >= condition.value
    if holds:
        return None
    return f"{condition.describe()} failed: got {actual!r}"


def evaluate_policy(
    rules: Any,
    resource: Any,
    default_effect: str = "deny",
) -> PolicyDecision:
    """Evaluate ordered ``rules`` against ``resource``; first match wins.

    ``rules`` must be a list or tuple of :class:`Rule` with unique names.
    ``resource`` must be a mapping of non-empty string names to supported
    scalars.  ``default_effect`` applies when no rule matches and must be a
    valid effect.  An empty rule table is valid and yields the default.
    """
    if not isinstance(rules, (list, tuple)):
        raise PolicyEvalError(f"rules must be a list or tuple, got {type(rules).__name__}")
    if not isinstance(default_effect, str) or default_effect not in EFFECTS:
        raise PolicyEvalError(
            f"default_effect must be one of {sorted(EFFECTS)}, got {default_effect!r}"
        )
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise PolicyEvalError(f"rules must hold Rule objects, got {type(rule).__name__}")
        if rule.name in seen:
            raise PolicyEvalError(f"duplicate rule name {rule.name!r}")
        seen.add(rule.name)
    checked = _check_resource(resource)

    # Every rule is checked, even those after the first match, so a malformed
    # record is reported no matter where it sits in the table.
    results: list[tuple[Rule, tuple[str, ...]]] = []
    for rule in rules:
        failures = []
        for condition in rule.conditions:
            failure = _check_condition(condition, checked)
            if failure is not None:
                failures.append(failure)
        results.append((rule, tuple(failures)))

    trace: list[TraceEntry] = []
    for rule, failures in results:
        if not failures:
            trace.append(TraceEntry(rule.name, True, ()))
            return PolicyDecision(rule.effect, rule.name, False, tuple(trace))
        trace.append(TraceEntry(rule.name, False, failures))
    return PolicyDecision(default_effect, None, True, tuple(trace))

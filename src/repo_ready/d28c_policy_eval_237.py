"""Evaluate ordered allow/deny rule tables against resource attributes.

A :class:`Rule` carries an ``effect`` (``"allow"`` or ``"deny"``) and a tuple
of :class:`Condition` objects that must *all* hold for the rule to match; a
rule without conditions matches every resource.  :func:`evaluate` walks the
rules in table order and stops at the first match, returning a
:class:`Decision` whose ``trace`` explains, rule by rule, why each evaluated
rule did or did not match.  When no rule matches the table's default effect
applies.

Resource attributes are a mapping of non-empty string keys to ``str``,
``int``, ``float`` or ``bool`` values.  Ordering operators (``lt``, ``le``,
``gt``, ``ge``) compare numbers only; booleans are never treated as numbers.
:func:`parse_rules` builds rules from plain mapping records (for example
decoded JSON) and rejects malformed records with :class:`PolicyError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ALLOW = "allow"
DENY = "deny"
EFFECTS = frozenset({ALLOW, DENY})

SCALAR_OPERATORS = frozenset({"eq", "ne"})
MEMBERSHIP_OPERATORS = frozenset({"in", "not_in"})
ORDERING_OPERATORS = frozenset({"lt", "le", "gt", "ge"})
EXISTS_OPERATOR = "exists"
OPERATORS = SCALAR_OPERATORS | MEMBERSHIP_OPERATORS | ORDERING_OPERATORS | {EXISTS_OPERATOR}

Scalar = str | int | float | bool

_RULE_KEYS = frozenset({"id", "effect", "conditions"})
_CONDITION_KEYS = frozenset({"attribute", "operator", "value"})


class PolicyError(ValueError):
    """Raised for malformed rules, conditions or attributes."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_scalar(value: object, what: str) -> None:
    if not isinstance(value, (str, int, float, bool)):
        raise PolicyError(f"{what} must be a str, int, float or bool, got {type(value).__name__}")
    if isinstance(value, float) and math.isnan(value):
        raise PolicyError(f"{what} must not be NaN")


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{what} must be a non-empty string")


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute.

    ``value`` is a scalar for ``eq``/``ne``, a number for ordering operators,
    a non-empty tuple of scalars for ``in``/``not_in`` and a bool for
    ``exists`` (``True`` requires the attribute, ``False`` its absence).
    """

    attribute: str
    operator: str
    value: Scalar | tuple[Scalar, ...]

    def __post_init__(self) -> None:
        _check_name(self.attribute, "condition attribute")
        if not isinstance(self.operator, str) or self.operator not in OPERATORS:
            raise PolicyError(
                f"unknown operator {self.operator!r}; expected one of {sorted(OPERATORS)}"
            )
        if self.operator in MEMBERSHIP_OPERATORS:
            if not isinstance(self.value, tuple) or not self.value:
                raise PolicyError(f"operator {self.operator!r} requires a non-empty tuple value")
            for item in self.value:
                _check_scalar(item, f"operator {self.operator!r} value item")
        elif self.operator in ORDERING_OPERATORS:
            if not _is_number(self.value):
                raise PolicyError(f"operator {self.operator!r} requires a numeric value")
            _check_scalar(self.value, f"operator {self.operator!r} value")
        elif self.operator == EXISTS_OPERATOR:
            if not isinstance(self.value, bool):
                raise PolicyError("operator 'exists' requires a bool value")
        else:
            _check_scalar(self.value, f"operator {self.operator!r} value")

    def test(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return whether the condition holds and a human-readable reason."""
        present = self.attribute in attributes
        if self.operator == EXISTS_OPERATOR:
            holds = present == self.value
            state = "present" if present else "absent"
            return holds, f"{self.attribute} is {state}"
        if not present:
            return False, f"{self.attribute} is absent"
        actual = attributes[self.attribute]
        if self.operator in ORDERING_OPERATORS and not _is_number(actual):
            return False, f"{self.attribute}={actual!r} is not numeric"
        holds = _apply(self.operator, actual, self.value)
        verdict = "satisfies" if holds else "fails"
        return holds, f"{self.attribute}={actual!r} {verdict} {self.operator} {self.value!r}"


def _same(left: Scalar, right: Scalar) -> bool:
    # Keep True distinct from 1 and "1" distinct from 1.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    return type(left) is type(right) and left == right


def _apply(operator: str, actual: Scalar, expected: Scalar | tuple[Scalar, ...]) -> bool:
    if operator == "eq":
        return _same(actual, expected)  # type: ignore[arg-type]
    if operator == "ne":
        return not _same(actual, expected)  # type: ignore[arg-type]
    if operator == "in":
        return any(_same(actual, item) for item in expected)  # type: ignore[union-attr]
    if operator == "not_in":
        return not any(_same(actual, item) for item in expected)  # type: ignore[union-attr]
    if operator == "lt":
        return actual < expected  # type: ignore[operator]
    if operator == "le":
        return actual <= expected  # type: ignore[operator]
    if operator == "gt":
        return actual > expected  # type: ignore[operator]
    return actual >= expected  # type: ignore[operator]


@dataclass(frozen=True)
class Rule:
    """An ordered table entry; matches when every condition holds."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.rule_id, "rule_id")
        if not isinstance(self.effect, str) or self.effect not in EFFECTS:
            raise PolicyError(f"rule {self.rule_id!r}: effect must be 'allow' or 'deny'")
        if not isinstance(self.conditions, tuple):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be a tuple")
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise PolicyError(f"rule {self.rule_id!r}: conditions must be Condition objects")


@dataclass(frozen=True)
class RuleTrace:
    """Why one evaluated rule did or did not match."""

    rule_id: str
    matched: bool
    reasons: tuple[str, ...]

    def describe(self) -> str:
        status = "matched" if self.matched else "skipped"
        detail = "; ".join(self.reasons) if self.reasons else "no conditions"
        return f"{self.rule_id}: {status} ({detail})"


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`evaluate`.

    ``matched_rule_id`` is ``None`` when the default effect applied.  ``trace``
    lists every evaluated rule in table order, ending at the first match.
    """

    effect: str
    matched_rule_id: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == ALLOW

    def explain(self) -> str:
        lines = [entry.describe() for entry in self.trace]
        if self.matched_rule_id is None:
            lines.append(f"no rule matched; default {self.effect}")
        else:
            lines.append(f"decision: {self.effect} by {self.matched_rule_id}")
        return "\n".join(lines)


def validate_attributes(attributes: Mapping[str, Scalar]) -> None:
    """Raise :class:`PolicyError` unless ``attributes`` is a valid mapping."""
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key in sorted(attributes, key=repr):
        _check_name(key, "attribute name")
        _check_scalar(attributes[key], f"attribute {key!r}")


def validate_rules(rules: Sequence[Rule]) -> None:
    """Raise :class:`PolicyError` for non-rules or duplicate rule ids."""
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PolicyError("rules must be a sequence of Rule objects")
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise PolicyError("rules must be a sequence of Rule objects")
        if rule.rule_id in seen:
            raise PolicyError(f"duplicate rule_id {rule.rule_id!r}")
        seen.add(rule.rule_id)


def evaluate(
    rules: Sequence[Rule],
    attributes: Mapping[str, Scalar],
    default_effect: str = DENY,
) -> Decision:
    """Apply the first rule whose conditions all hold to ``attributes``."""
    validate_rules(rules)
    validate_attributes(attributes)
    if not isinstance(default_effect, str) or default_effect not in EFFECTS:
        raise PolicyError("default_effect must be 'allow' or 'deny'")
    trace: list[RuleTrace] = []
    for rule in rules:
        reasons: list[str] = []
        matched = True
        for condition in rule.conditions:
            holds, reason = condition.test(attributes)
            reasons.append(reason)
            if not holds:
                matched = False
                break
        trace.append(RuleTrace(rule.rule_id, matched, tuple(reasons)))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default_effect, None, tuple(trace))


def _parse_condition(record: object, where: str) -> Condition:
    if not isinstance(record, Mapping):
        raise PolicyError(f"{where}: condition must be a mapping")
    unknown = set(record) - _CONDITION_KEYS
    if unknown:
        raise PolicyError(f"{where}: unknown condition keys {sorted(map(str, unknown))}")
    for key in ("attribute", "operator"):
        if key not in record:
            raise PolicyError(f"{where}: condition is missing {key!r}")
    operator = record["operator"]
    if "value" not in record:
        if operator != EXISTS_OPERATOR:
            raise PolicyError(f"{where}: condition is missing 'value'")
        value: object = True
    else:
        value = record["value"]
    if isinstance(value, list) and isinstance(operator, str) and operator in MEMBERSHIP_OPERATORS:
        value = tuple(value)
    try:
        return Condition(record["attribute"], operator, value)  # type: ignore[arg-type]
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None


def parse_rules(records: Sequence[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Build an ordered rule table from mapping records.

    Each record needs ``id`` and ``effect`` and may have ``conditions`` (a
    list of ``{"attribute", "operator", "value"}`` mappings; ``value`` may be
    omitted for ``exists``).  Table order is preserved.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise PolicyError("records must be a sequence of mappings")
    rules: list[Rule] = []
    for index, record in enumerate(records):
        where = f"record {index}"
        if not isinstance(record, Mapping):
            raise PolicyError(f"{where}: must be a mapping")
        unknown = set(record) - _RULE_KEYS
        if unknown:
            raise PolicyError(f"{where}: unknown keys {sorted(map(str, unknown))}")
        for key in ("id", "effect"):
            if key not in record:
                raise PolicyError(f"{where}: missing {key!r}")
        raw_conditions = record.get("conditions", ())
        if isinstance(raw_conditions, (str, bytes)) or not isinstance(raw_conditions, Sequence):
            raise PolicyError(f"{where}: conditions must be a list")
        conditions = tuple(
            _parse_condition(item, f"{where} condition {position}")
            for position, item in enumerate(raw_conditions)
        )
        try:
            rules.append(Rule(record["id"], record["effect"], conditions))  # type: ignore[arg-type]
        except PolicyError as exc:
            raise PolicyError(f"{where}: {exc}") from None
    validate_rules(rules)
    return tuple(rules)

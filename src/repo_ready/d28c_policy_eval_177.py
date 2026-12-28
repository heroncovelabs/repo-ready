"""Evaluate ordered allow/deny rule tables against resource attributes.

A rule table is an ordered sequence of :class:`Rule` objects.  Each rule has
an effect (:data:`ALLOW` or :data:`DENY`) and a tuple of :class:`Condition`
objects that must *all* hold for the rule to match; a rule without
conditions matches every resource.  :func:`evaluate` walks the table in order
and stops at the first matching rule, returning a :class:`Decision` whose
trace explains why each examined rule did or did not match.  When no rule
matches, the caller-supplied default effect applies.

Rule tables can be built directly or parsed from plain mapping records with
:func:`parse_rules`, which rejects malformed records with ``ValueError``
(or ``TypeError`` for wrong types).  Evaluation is pure and deterministic:
identical inputs always yield identical decisions and traces.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "OPERATORS",
    "AttributeValue",
    "Condition",
    "Decision",
    "Rule",
    "TraceEntry",
    "evaluate",
    "explain",
    "parse_rules",
]

ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)

_SCALAR_OPERATORS = ("eq", "ne")
_ORDERING_OPERATORS = ("lt", "le", "gt", "ge")
_MEMBERSHIP_OPERATORS = ("in", "not_in")
OPERATORS = _SCALAR_OPERATORS + _ORDERING_OPERATORS + _MEMBERSHIP_OPERATORS + ("exists",)

AttributeValue = Union[str, int, float, bool]

_RULE_KEYS = frozenset({"id", "effect", "conditions"})
_CONDITION_KEYS = frozenset({"attribute", "operator", "value"})


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _check_scalar(value: object, what: str) -> AttributeValue:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"{what} must be a str, int, float or bool, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same_kind(left: AttributeValue, right: AttributeValue) -> bool:
    """Return whether ``left`` and ``right`` compare without cross-type surprises.

    Booleans only equal booleans, numbers only equal numbers, strings only
    equal strings, so ``True`` never matches ``1``.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool)
    if _is_number(left) or _is_number(right):
        return _is_number(left) and _is_number(right)
    return True


def _equals(left: AttributeValue, right: AttributeValue) -> bool:
    return _same_kind(left, right) and left == right


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute.

    ``value`` is a scalar for ``eq``/``ne``, a number for ``lt``/``le``/
    ``gt``/``ge``, a non-empty tuple of scalars for ``in``/``not_in`` and
    ``None`` for ``exists``.  A missing attribute fails every operator,
    including ``ne`` and ``not_in``.
    """

    attribute: str
    operator: str
    value: AttributeValue | tuple[AttributeValue, ...] | None = None

    def __post_init__(self) -> None:
        _check_name(self.attribute, "condition attribute")
        if self.operator not in OPERATORS:
            raise ValueError(
                f"unknown operator {self.operator!r}; expected one of {', '.join(OPERATORS)}"
            )
        if self.operator == "exists":
            if self.value is not None:
                raise ValueError("operator 'exists' takes no value")
        elif self.operator in _MEMBERSHIP_OPERATORS:
            if not isinstance(self.value, tuple):
                raise TypeError(f"operator {self.operator!r} requires a tuple of values")
            if not self.value:
                raise ValueError(f"operator {self.operator!r} requires at least one value")
            for item in self.value:
                _check_scalar(item, f"{self.operator!r} value")
        elif self.operator in _ORDERING_OPERATORS:
            if not _is_number(self.value):
                raise TypeError(f"operator {self.operator!r} requires a numeric value")
            _check_scalar(self.value, f"{self.operator!r} value")
        else:
            _check_scalar(self.value, f"{self.operator!r} value")

    def describe(self) -> str:
        """Return a short human-readable form such as ``env eq 'prod'``."""
        if self.operator == "exists":
            return f"{self.attribute} exists"
        if isinstance(self.value, tuple):
            values = ", ".join(repr(item) for item in self.value)
            return f"{self.attribute} {self.operator} [{values}]"
        return f"{self.attribute} {self.operator} {self.value!r}"

    def holds(self, attributes: Mapping[str, AttributeValue]) -> bool:
        """Return whether this condition is satisfied by ``attributes``."""
        if self.attribute not in attributes:
            return False
        if self.operator == "exists":
            return True
        actual = attributes[self.attribute]
        expected = self.value
        if self.operator == "eq":
            return _equals(actual, expected)
        if self.operator == "ne":
            return not _equals(actual, expected)
        if self.operator in _MEMBERSHIP_OPERATORS:
            found = any(_equals(actual, item) for item in expected)
            return found if self.operator == "in" else not found
        if not _is_number(actual):
            return False
        if self.operator == "lt":
            return actual < expected
        if self.operator == "le":
            return actual <= expected
        if self.operator == "gt":
            return actual > expected
        return actual >= expected


@dataclass(frozen=True)
class Rule:
    """An ordered table entry: ``effect`` applies when all conditions hold."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.rule_id, "rule id")
        if self.effect not in EFFECTS:
            raise ValueError(f"rule {self.rule_id!r}: effect must be 'allow' or 'deny'")
        if not isinstance(self.conditions, tuple):
            raise TypeError(f"rule {self.rule_id!r}: conditions must be a tuple")
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise TypeError(f"rule {self.rule_id!r}: conditions must be Condition objects")


@dataclass(frozen=True)
class TraceEntry:
    """Why one examined rule did or did not match."""

    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The outcome of :func:`evaluate`.

    ``matched_rule_id`` is ``None`` when no rule matched and the default
    effect applied.  ``trace`` lists every examined rule in table order, up
    to and including the first match.
    """

    effect: str
    matched_rule_id: str | None
    trace: tuple[TraceEntry, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == ALLOW


def _parse_condition(record: object, where: str) -> Condition:
    if not isinstance(record, Mapping):
        raise TypeError(f"{where} must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _CONDITION_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")
    for key in ("attribute", "operator"):
        if key not in record:
            raise ValueError(f"{where} is missing {key!r}")
    value = record.get("value")
    if isinstance(value, (list, tuple)):
        value = tuple(value)
    return Condition(record["attribute"], record["operator"], value)


def parse_rules(records: Sequence[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Build an ordered rule table from plain mapping records.

    Each record needs ``id`` and ``effect`` and may carry ``conditions``, a
    list of ``{"attribute", "operator", "value"}`` mappings.  Unknown keys,
    missing keys and duplicate rule ids are rejected.  An empty sequence
    yields an empty table.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    rules: list[Rule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"rule record {index}"
        if not isinstance(record, Mapping):
            raise TypeError(f"{where} must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RULE_KEYS)
        if unknown:
            raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")
        for key in ("id", "effect"):
            if key not in record:
                raise ValueError(f"{where} is missing {key!r}")
        raw_conditions = record.get("conditions", ())
        if isinstance(raw_conditions, (str, bytes)) or not isinstance(raw_conditions, Sequence):
            raise TypeError(f"{where}: conditions must be a list of mappings")
        conditions = tuple(
            _parse_condition(item, f"{where} condition {position}")
            for position, item in enumerate(raw_conditions)
        )
        rule = Rule(record["id"], record["effect"], conditions)
        if rule.rule_id in seen:
            raise ValueError(f"duplicate rule id {rule.rule_id!r}")
        seen.add(rule.rule_id)
        rules.append(rule)
    return tuple(rules)


def _check_attributes(attributes: object) -> Mapping[str, AttributeValue]:
    if not isinstance(attributes, Mapping):
        raise TypeError("attributes must be a mapping")
    for key, value in attributes.items():
        _check_name(key, "attribute name")
        _check_scalar(value, f"attribute {key!r}")
    return attributes


def _match_reason(rule: Rule, attributes: Mapping[str, AttributeValue]) -> tuple[bool, str]:
    for condition in rule.conditions:
        if condition.attribute not in attributes:
            return False, f"attribute {condition.attribute!r} is missing"
        if not condition.holds(attributes):
            actual = attributes[condition.attribute]
            return False, f"failed {condition.describe()} (actual {actual!r})"
    if not rule.conditions:
        return True, "no conditions; matches any resource"
    matched = "; ".join(condition.describe() for condition in rule.conditions)
    return True, f"matched {matched}"


def evaluate(
    rules: Sequence[Rule],
    attributes: Mapping[str, AttributeValue],
    default: str = DENY,
) -> Decision:
    """Evaluate ``rules`` in order against ``attributes``; first match wins.

    Returns a :class:`Decision` with the winning effect (``default`` when
    nothing matches, including for an empty table) and a trace of every
    examined rule.  Raises ``TypeError``/``ValueError`` on malformed input.
    """
    if default not in EFFECTS:
        raise ValueError("default must be 'allow' or 'deny'")
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise TypeError("rules must be a sequence of Rule objects")
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError("rules must be a sequence of Rule objects")
    attributes = _check_attributes(attributes)

    trace: list[TraceEntry] = []
    for rule in rules:
        matched, reason = _match_reason(rule, attributes)
        trace.append(TraceEntry(rule.rule_id, matched, reason))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default, None, tuple(trace))


def explain(decision: Decision) -> str:
    """Render ``decision`` as deterministic, newline-separated text."""
    if not isinstance(decision, Decision):
        raise TypeError("decision must be a Decision")
    if decision.matched_rule_id is None:
        lines = [f"decision: {decision.effect} (default; no rule matched)"]
    else:
        lines = [f"decision: {decision.effect} (rule {decision.matched_rule_id!r})"]
    for position, entry in enumerate(decision.trace, start=1):
        status = "match" if entry.matched else "skip"
        lines.append(f"  {position}. {entry.rule_id}: {status} - {entry.reason}")
    return "\n".join(lines)

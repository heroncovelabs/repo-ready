"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-087).  A rule table is an ordered sequence
of :class:`Rule` objects; :func:`parse_rules` builds one from plain mappings::

    {"name": "admins", "effect": "allow",
     "when": [{"attr": "role", "op": "eq", "value": "admin"}]}

A rule matches when every one of its conditions holds (a rule without
conditions matches everything).  :func:`evaluate` walks the table in order and
the first matching rule decides; when none matches, the ``default`` effect
applies.  The returned :class:`Decision` carries a trace with one
:class:`TraceStep` per rule examined, up to and including the deciding rule,
so every decision can be explained.

Condition operators:

- ``eq`` / ``ne``: equal / not equal to ``value``;
- ``in`` / ``not_in``: member / not a member of the non-empty list ``value``;
- ``lt`` / ``le`` / ``gt`` / ``ge``: ordered comparison with ``value``.

Comparisons are type-strict: booleans, numbers, strings and ``None`` never
equal one another (``True`` does not equal ``1``), and ordered comparisons
between a number and a string do not hold.  A condition on an attribute that
is absent from the resource never holds, whatever its operator.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "Decision",
    "Rule",
    "TraceStep",
    "evaluate",
    "parse_rules",
]

#: Allowed rule effects.
EFFECTS = ("allow", "deny")

_Scalar = str | int | float | bool | None

_ORDERED: dict[str, Callable[[object, object], bool]] = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}

#: Supported condition operators.
OPERATORS = ("eq", "ne", "in", "not_in", *_ORDERED)

_RULE_KEYS = frozenset({"name", "effect", "when"})
_CONDITION_KEYS = frozenset({"attr", "op", "value"})


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "str"
    raise ValueError(f"unsupported value {value!r}; expected str, number, bool or None")


def _equal(left: object, right: object) -> bool:
    return _kind(left) == _kind(right) and left == right


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute against ``value``."""

    attr: str
    op: str
    value: _Scalar | tuple[_Scalar, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.attr, str) or not self.attr.strip():
            raise ValueError(f"condition attr must be a non-empty string, got {self.attr!r}")
        if self.op not in OPERATORS:
            raise ValueError(f"unknown operator {self.op!r}; expected one of {OPERATORS}")
        if self.op in ("in", "not_in"):
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError(f"{self.op!r} needs a non-empty list value, got {self.value!r}")
            for item in self.value:
                _kind(item)
        elif self.op in _ORDERED:
            if _kind(self.value) not in ("number", "str"):
                raise ValueError(f"{self.op!r} needs a number or string value, got {self.value!r}")
        else:
            _kind(self.value)

    def holds(self, actual: object) -> bool:
        """Return whether the attribute value ``actual`` satisfies the condition."""
        if self.op == "eq":
            return _equal(actual, self.value)
        if self.op == "ne":
            return not _equal(actual, self.value)
        if self.op == "in":
            return any(_equal(actual, item) for item in self.value)  # type: ignore[union-attr]
        if self.op == "not_in":
            return not any(_equal(actual, item) for item in self.value)  # type: ignore[union-attr]
        if _kind(actual) != _kind(self.value):
            return False
        return _ORDERED[self.op](actual, self.value)

    def describe(self) -> str:
        value = list(self.value) if isinstance(self.value, tuple) else self.value
        return f"{self.attr} {self.op} {value!r}"


@dataclass(frozen=True)
class Rule:
    """A named rule whose ``effect`` applies when all ``conditions`` hold."""

    name: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"rule name must be a non-empty string, got {self.name!r}")
        if self.effect not in EFFECTS:
            raise ValueError(
                f"rule {self.name!r} effect must be one of {EFFECTS}, got {self.effect!r}"
            )
        if not isinstance(self.conditions, tuple) or not all(
            isinstance(c, Condition) for c in self.conditions
        ):
            raise ValueError(f"rule {self.name!r} conditions must be a tuple of Condition")


@dataclass(frozen=True)
class TraceStep:
    """The outcome of examining one rule during evaluation."""

    index: int
    rule: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The final effect, the deciding rule (``None`` for the default) and trace."""

    effect: str
    rule: str | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"

    def explain(self) -> str:
        """Return the trace as one line per step plus the final decision."""
        lines = [step.reason for step in self.trace]
        if self.rule is None:
            lines.append(f"no rule matched; default {self.effect!r}")
        else:
            lines.append(f"decision {self.effect!r} by rule {self.rule!r}")
        return "\n".join(lines)


def _parse_condition(record: object, where: str) -> Condition:
    if not isinstance(record, Mapping):
        raise ValueError(f"{where} must be a mapping, got {record!r}")
    keys = set(record)
    if keys - _CONDITION_KEYS or not {"attr", "op"} <= keys:
        raise ValueError(
            f"{where} must have keys 'attr', 'op' and optional 'value', "
            f"got {sorted(map(str, keys))}"
        )
    value = record.get("value")
    if isinstance(value, list):
        value = tuple(value)
    return Condition(attr=record["attr"], op=record["op"], value=value)


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Build an ordered rule table from mappings, preserving their order.

    Raises :class:`ValueError` for a malformed record, an unknown key, or a
    duplicate rule name.
    """
    rules: list[Rule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"rule #{index}"
        if not isinstance(record, Mapping):
            raise ValueError(f"{where} must be a mapping, got {record!r}")
        unknown = set(record) - _RULE_KEYS
        if unknown:
            raise ValueError(f"{where} has unknown keys {sorted(map(str, unknown))}")
        when = record.get("when", [])
        if not isinstance(when, (list, tuple)):
            raise ValueError(f"{where} 'when' must be a list, got {when!r}")
        conditions = tuple(
            _parse_condition(item, f"{where} condition #{i}") for i, item in enumerate(when)
        )
        rule = Rule(
            name=record.get("name"),  # type: ignore[arg-type]
            effect=record.get("effect"),  # type: ignore[arg-type]
            conditions=conditions,
        )
        if rule.name in seen:
            raise ValueError(f"duplicate rule name {rule.name!r}")
        seen.add(rule.name)
        rules.append(rule)
    return tuple(rules)


def _examine(index: int, rule: Rule, attributes: Mapping[str, object]) -> TraceStep:
    prefix = f"rule {index} {rule.name!r}"
    for condition in rule.conditions:
        if condition.attr not in attributes:
            reason = f"{prefix} skipped: {condition.describe()} failed (attribute missing)"
            return TraceStep(index, rule.name, False, reason)
        actual = attributes[condition.attr]
        if not condition.holds(actual):
            reason = f"{prefix} skipped: {condition.describe()} failed (actual {actual!r})"
            return TraceStep(index, rule.name, False, reason)
    held = "; ".join(c.describe() for c in rule.conditions) or "no conditions"
    return TraceStep(index, rule.name, True, f"{prefix} matched ({rule.effect}): {held}")


def evaluate(
    rules: Sequence[Rule], attributes: Mapping[str, object], *, default: str = "deny"
) -> Decision:
    """Return the decision of the first rule in ``rules`` matching ``attributes``.

    Raises :class:`ValueError` when ``default`` is not an effect, an entry of
    ``rules`` is not a :class:`Rule`, or ``attributes`` is not a mapping of
    string keys to str, number, bool or ``None`` values.
    """
    if default not in EFFECTS:
        raise ValueError(f"default must be one of {EFFECTS}, got {default!r}")
    if not isinstance(attributes, Mapping):
        raise ValueError(f"attributes must be a mapping, got {attributes!r}")
    for key, value in attributes.items():
        if not isinstance(key, str):
            raise ValueError(f"attribute names must be strings, got {key!r}")
        _kind(value)
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise ValueError(f"rules[{index}] must be a Rule, got {rule!r}")
    trace: list[TraceStep] = []
    for index, rule in enumerate(rules):
        step = _examine(index, rule, attributes)
        trace.append(step)
        if step.matched:
            return Decision(effect=rule.effect, rule=rule.name, trace=tuple(trace))
    return Decision(effect=default, rule=None, trace=tuple(trace))

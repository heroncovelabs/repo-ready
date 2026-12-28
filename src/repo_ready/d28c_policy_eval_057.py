"""Evaluate ordered allow/deny rule tables against resource attributes.

A :class:`Rule` carries an :class:`Effect` and a tuple of :class:`Condition`
objects that must all hold for the rule to match; a rule with no conditions
matches every resource.  :func:`evaluate` walks the rules in table order and
stops at the first match, returning a :class:`Decision` whose ``trace`` lists
one :class:`RuleTrace` per rule examined, each with a human-readable reason.
When no rule matches, the table's default effect applies (deny unless told
otherwise).

Attribute values are scalars: ``str``, ``int``, ``float`` or ``bool``.  The
ordering operators (``lt``, ``le``, ``gt``, ``ge``) compare numbers only;
``bool`` is never treated as a number.  An absent attribute satisfies only the
negative operators (``ne``, ``not_in``); otherwise an absent or incomparable
attribute simply fails the condition, and the trace says why.

:func:`parse_rules` builds rules from plain mapping records (for example
decoded JSON) and raises :class:`PolicyError` naming the offending record for
anything malformed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

Scalar = str | int | float | bool


class PolicyError(ValueError):
    """Raised for malformed rules, records or attributes."""


class Effect(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


class Operator(str, Enum):
    EQ = "eq"
    NE = "ne"
    IN = "in"
    NOT_IN = "not_in"
    EXISTS = "exists"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


_ORDERING = {
    Operator.LT: (lambda a, b: a < b, "<"),
    Operator.LE: (lambda a, b: a <= b, "<="),
    Operator.GT: (lambda a, b: a > b, ">"),
    Operator.GE: (lambda a, b: a >= b, ">="),
}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_scalar(value: object, where: str) -> None:
    if not isinstance(value, (str, int, float, bool)):
        raise PolicyError(f"{where}: expected str, int, float or bool, got {type(value).__name__}")
    if isinstance(value, float) and math.isnan(value):
        raise PolicyError(f"{where}: NaN is not allowed")


def _check_name(value: object, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{where}: expected a non-empty string")


def _same_value(left: Scalar, right: Scalar) -> bool:
    # Keep True distinct from 1 and "1" distinct from 1.
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if _is_number(left) and _is_number(right):
        return left == right
    return type(left) is type(right) and left == right


@dataclass(frozen=True)
class Condition:
    """A single test of one attribute.

    ``value`` is a scalar for ``eq``/``ne`` and the ordering operators, a
    non-empty tuple of scalars for ``in``/``not_in`` and ``None`` for
    ``exists``.
    """

    attribute: str
    operator: Operator
    value: Scalar | tuple[Scalar, ...] | None = None

    def __post_init__(self) -> None:
        _check_name(self.attribute, "condition attribute")
        if not isinstance(self.operator, Operator):
            raise PolicyError(f"condition operator: expected Operator, got {self.operator!r}")
        op = self.operator
        if op is Operator.EXISTS:
            if self.value is not None:
                raise PolicyError("condition 'exists' takes no value")
        elif op in (Operator.IN, Operator.NOT_IN):
            if not isinstance(self.value, tuple) or not self.value:
                raise PolicyError(f"condition '{op.value}' needs a non-empty tuple of values")
            for item in self.value:
                _check_scalar(item, f"condition '{op.value}' value")
        else:
            _check_scalar(self.value, f"condition '{op.value}' value")
            if op in _ORDERING and not _is_number(self.value):
                raise PolicyError(f"condition '{op.value}' needs a numeric value")

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return whether the condition holds and a short explanation."""
        name, op = self.attribute, self.operator
        if name not in attributes:
            if op is Operator.NOT_IN or op is Operator.NE:
                return True, f"{name} is absent"
            return False, f"{name} is absent"
        actual = attributes[name]
        if op is Operator.EXISTS:
            return True, f"{name} is present"
        if op is Operator.EQ:
            ok = _same_value(actual, self.value)
            return ok, f"{name}={actual!r} {'==' if ok else '!='} {self.value!r}"
        if op is Operator.NE:
            ok = not _same_value(actual, self.value)
            return ok, f"{name}={actual!r} {'!=' if ok else '=='} {self.value!r}"
        if op in (Operator.IN, Operator.NOT_IN):
            member = any(_same_value(actual, item) for item in self.value)
            ok = member if op is Operator.IN else not member
            relation = "in" if member else "not in"
            return ok, f"{name}={actual!r} {relation} {list(self.value)!r}"
        compare, symbol = _ORDERING[op]
        if not _is_number(actual):
            return False, f"{name}={actual!r} is not numeric"
        ok = compare(actual, self.value)
        return ok, f"{name}={actual!r} {'' if ok else 'not '}{symbol} {self.value!r}"


@dataclass(frozen=True)
class Rule:
    """An ordered table entry: ``effect`` applies when all conditions hold."""

    rule_id: str
    effect: Effect
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.rule_id, "rule id")
        if not isinstance(self.effect, Effect):
            raise PolicyError(f"rule {self.rule_id!r}: expected Effect, got {self.effect!r}")
        if not isinstance(self.conditions, tuple) or not all(
            isinstance(c, Condition) for c in self.conditions
        ):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be a tuple of Condition")


@dataclass(frozen=True)
class RuleTrace:
    """Outcome of examining one rule during evaluation."""

    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Final effect, the rule that produced it (``None`` for the default)
    and the trace of every rule examined, in table order."""

    effect: Effect
    rule_id: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect is Effect.ALLOW

    def explain(self) -> str:
        """Render the trace as one line per rule plus a verdict line."""
        lines = [
            f"{'MATCH' if step.matched else 'skip '} {step.rule_id}: {step.reason}"
            for step in self.trace
        ]
        source = f"rule {self.rule_id}" if self.rule_id is not None else "default"
        lines.append(f"=> {self.effect.value} ({source})")
        return "\n".join(lines)


def validate_attributes(attributes: Mapping[str, Scalar]) -> dict[str, Scalar]:
    """Return a plain copy of ``attributes`` after checking keys and values."""
    if not isinstance(attributes, Mapping):
        raise PolicyError(f"attributes: expected a mapping, got {type(attributes).__name__}")
    checked: dict[str, Scalar] = {}
    for key, value in attributes.items():
        _check_name(key, "attribute name")
        _check_scalar(value, f"attribute {key!r}")
        checked[key] = value
    return checked


def _validate_rules(rules: Sequence[Rule], label: str = "rules") -> tuple[Rule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PolicyError(f"{label}: expected a sequence of Rule")
    seen: set[str] = set()
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise PolicyError(f"{label}[{index}]: expected Rule, got {type(rule).__name__}")
        if rule.rule_id in seen:
            raise PolicyError(f"{label}[{index}]: duplicate rule id {rule.rule_id!r}")
        seen.add(rule.rule_id)
    return tuple(rules)


def evaluate(
    rules: Sequence[Rule],
    attributes: Mapping[str, Scalar],
    default: Effect = Effect.DENY,
) -> Decision:
    """Apply the first matching rule in ``rules`` to ``attributes``."""
    table = _validate_rules(rules)
    attrs = validate_attributes(attributes)
    if not isinstance(default, Effect):
        raise PolicyError(f"default: expected Effect, got {default!r}")
    trace: list[RuleTrace] = []
    for rule in table:
        matched, reason = _match_rule(rule, attrs)
        trace.append(RuleTrace(rule.rule_id, matched, reason))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default, None, tuple(trace))


def _match_rule(rule: Rule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    if not rule.conditions:
        return True, "no conditions (matches all)"
    reasons: list[str] = []
    for condition in rule.conditions:
        ok, reason = condition.check(attributes)
        if not ok:
            return False, reason
        reasons.append(reason)
    return True, "; ".join(reasons)


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Build rules from records shaped like::

        {"id": "r1", "effect": "allow",
         "when": [{"attribute": "env", "op": "eq", "value": "prod"}]}

    ``when`` is optional; list values for ``in``/``not_in`` become tuples.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise PolicyError("records: expected an iterable of mappings")
    rules = tuple(_parse_rule(record, index) for index, record in enumerate(records))
    return _validate_rules(rules, "records")


def _parse_rule(record: object, index: int) -> Rule:
    where = f"records[{index}]"
    if not isinstance(record, Mapping):
        raise PolicyError(f"{where}: expected a mapping, got {type(record).__name__}")
    unknown = sorted(set(record) - {"id", "effect", "when"})
    if unknown:
        raise PolicyError(f"{where}: unknown keys {unknown}")
    if "id" not in record or "effect" not in record:
        raise PolicyError(f"{where}: 'id' and 'effect' are required")
    effect = record["effect"]
    try:
        parsed_effect = Effect(effect)
    except ValueError:
        raise PolicyError(f"{where}: unknown effect {effect!r}") from None
    when = record.get("when", [])
    if not isinstance(when, (list, tuple)):
        raise PolicyError(f"{where}: 'when' must be a list")
    conditions = tuple(_parse_condition(item, f"{where}.when[{i}]") for i, item in enumerate(when))
    try:
        return Rule(record["id"], parsed_effect, conditions)
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None


def _parse_condition(item: object, where: str) -> Condition:
    if not isinstance(item, Mapping):
        raise PolicyError(f"{where}: expected a mapping, got {type(item).__name__}")
    unknown = sorted(set(item) - {"attribute", "op", "value"})
    if unknown:
        raise PolicyError(f"{where}: unknown keys {unknown}")
    if "attribute" not in item or "op" not in item:
        raise PolicyError(f"{where}: 'attribute' and 'op' are required")
    op = item["op"]
    try:
        operator = Operator(op)
    except ValueError:
        raise PolicyError(f"{where}: unknown operator {op!r}") from None
    value = item.get("value")
    if isinstance(value, list):
        value = tuple(value)
    try:
        return Condition(item["attribute"], operator, value)
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None

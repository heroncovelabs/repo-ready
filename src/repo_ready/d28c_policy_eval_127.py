"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-127).  :func:`parse_rules` turns raw rule
records, mappings with:

- ``name``: unique, non-empty rule identifier, required;
- ``effect``: ``"allow"`` or ``"deny"``, required;
- ``when``: a list of condition mappings, optional (an empty list matches
  every resource).

into validated :class:`Rule` objects.  Each condition mapping has an
``attribute`` name, an ``op`` from :data:`OPERATORS` and, except for
``exists``/``missing``, a ``value``:

- ``eq`` / ``ne``: equality against a scalar;
- ``in`` / ``not_in``: membership in a non-empty list of scalars;
- ``lt`` / ``le`` / ``gt`` / ``ge``: numeric comparison;
- ``exists`` / ``missing``: presence of the attribute.

:func:`evaluate` walks the rules in table order and stops at the first rule
whose conditions all hold.  The returned :class:`Decision` carries a trace of
every rule inspected, each with a human readable reason, so the outcome is
fully explained and deterministic.  When no rule matches, the ``default``
effect applies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
    "render_trace",
]

EFFECTS = ("allow", "deny")
OPERATORS = ("eq", "ne", "in", "not_in", "lt", "le", "gt", "ge", "exists", "missing")

_PRESENCE_OPERATORS = frozenset({"exists", "missing"})
_MEMBERSHIP_OPERATORS = frozenset({"in", "not_in"})
_NUMERIC_OPERATORS = frozenset({"lt", "le", "gt", "ge"})
_SCALAR_TYPES = (str, int, float, bool)

Scalar = str | int | float | bool


@dataclass(frozen=True)
class Condition:
    """One attribute test; ``value`` is ``None`` for presence operators."""

    attribute: str
    op: str
    value: Scalar | tuple[Scalar, ...] | None = None


@dataclass(frozen=True)
class Rule:
    """A named rule that applies ``effect`` when all ``conditions`` hold."""

    name: str
    effect: str
    conditions: tuple[Condition, ...] = ()


@dataclass(frozen=True)
class TraceStep:
    """The outcome of checking one rule, in table order."""

    index: int
    rule: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The final effect, the rule that produced it and the evaluation trace."""

    effect: str
    matched_rule: str | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse_condition(record: object, where: str) -> Condition:
    if not isinstance(record, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(record).__name__}")
    unknown = sorted(set(record) - {"attribute", "op", "value"})
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(map(str, unknown))}")
    attribute = _require_str(record.get("attribute"), f"{where}.attribute")
    op = record.get("op")
    if op not in OPERATORS:
        raise ValueError(f"{where}.op must be one of {', '.join(OPERATORS)}, got {op!r}")

    if op in _PRESENCE_OPERATORS:
        if "value" in record:
            raise ValueError(f"{where}.value is not allowed for op {op!r}")
        return Condition(attribute, op)
    if "value" not in record:
        raise ValueError(f"{where}.value is required for op {op!r}")

    value = record["value"]
    if op in _MEMBERSHIP_OPERATORS:
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{where}.value must be a non-empty list for op {op!r}")
        if not all(isinstance(item, _SCALAR_TYPES) for item in value):
            raise ValueError(f"{where}.value items must be scalars, got {value!r}")
        return Condition(attribute, op, tuple(value))
    if op in _NUMERIC_OPERATORS:
        if not _is_number(value):
            raise ValueError(f"{where}.value must be a number for op {op!r}, got {value!r}")
        return Condition(attribute, op, value)
    if not isinstance(value, _SCALAR_TYPES):
        raise ValueError(f"{where}.value must be a scalar for op {op!r}, got {value!r}")
    return Condition(attribute, op, value)


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Validate raw rule records, preserving their order.

    Raises :class:`ValueError` for any malformed record, naming its position.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of rule mappings")
    rules: list[Rule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"rule[{index}]"
        if not isinstance(record, Mapping):
            raise ValueError(f"{where} must be a mapping, got {type(record).__name__}")
        unknown = sorted(set(record) - {"name", "effect", "when"})
        if unknown:
            raise ValueError(f"{where} has unknown keys: {', '.join(map(str, unknown))}")
        name = _require_str(record.get("name"), f"{where}.name")
        if name in seen:
            raise ValueError(f"{where}.name duplicates an earlier rule: {name!r}")
        seen.add(name)
        effect = record.get("effect")
        if effect not in EFFECTS:
            raise ValueError(f"{where}.effect must be 'allow' or 'deny', got {effect!r}")
        when = record.get("when", [])
        if not isinstance(when, (list, tuple)):
            raise ValueError(f"{where}.when must be a list of conditions")
        conditions = tuple(
            _parse_condition(item, f"{where}.when[{position}]")
            for position, item in enumerate(when)
        )
        rules.append(Rule(name, effect, conditions))
    return tuple(rules)


def _check(condition: Condition, attributes: Mapping[str, object]) -> str | None:
    """Return ``None`` when ``condition`` holds, otherwise why it failed."""
    name, op, expected = condition.attribute, condition.op, condition.value
    present = name in attributes
    if op == "exists":
        return None if present else f"{name} is missing"
    if op == "missing":
        return f"{name} is present" if present else None
    if not present:
        return f"{name} is missing"

    actual = attributes[name]
    if op in _NUMERIC_OPERATORS:
        if not _is_number(actual):
            return f"{name}={actual!r} is not a number"
        holds = {
            "lt": actual < expected,
            "le": actual <= expected,
            "gt": actual > expected,
            "ge": actual >= expected,
        }[op]
    elif op in _MEMBERSHIP_OPERATORS:
        holds = (actual in expected) == (op == "in")
    else:
        holds = (actual == expected) == (op == "eq")
    return None if holds else f"{name}={actual!r} fails {op} {expected!r}"


def evaluate(
    rules: Iterable[Rule],
    attributes: Mapping[str, object],
    *,
    default: str = "deny",
) -> Decision:
    """Apply the first rule whose conditions all hold, else ``default``."""
    if default not in EFFECTS:
        raise ValueError(f"default must be 'allow' or 'deny', got {default!r}")
    if not isinstance(attributes, Mapping):
        raise ValueError("attributes must be a mapping")
    for key in attributes:
        if not isinstance(key, str) or not key:
            raise ValueError(f"attribute names must be non-empty strings, got {key!r}")

    trace: list[TraceStep] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise ValueError(f"rules[{index}] must be a Rule, got {type(rule).__name__}")
        failure = next(
            (reason for c in rule.conditions if (reason := _check(c, attributes))),
            None,
        )
        if failure is not None:
            trace.append(TraceStep(index, rule.name, False, failure))
            continue
        reason = "all conditions hold" if rule.conditions else "rule has no conditions"
        trace.append(TraceStep(index, rule.name, True, reason))
        return Decision(rule.effect, rule.name, tuple(trace))
    return Decision(default, None, tuple(trace))


def render_trace(decision: Decision) -> str:
    """Render ``decision`` as plain text, one line per inspected rule."""
    lines = [
        f"#{step.index} {step.rule}: {'match' if step.matched else 'skip'} ({step.reason})"
        for step in decision.trace
    ]
    source = decision.matched_rule if decision.matched_rule else "default"
    lines.append(f"=> {decision.effect} by {source}")
    return "\n".join(lines)

"""Evaluate ordered allow/deny rule tables against resource attributes.

A rule table is an ordered sequence of :class:`Rule` objects.  Each rule has an
``effect`` (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition` objects
that must *all* hold for the rule to match; a rule with no conditions matches
every resource.  :func:`evaluate` walks the table in order and the first
matching rule decides the outcome.  If nothing matches, the ``default`` effect
applies.

The returned :class:`Decision` carries a trace with one :class:`TraceStep` per
rule that was examined (in table order, stopping at the first match), so the
outcome can be explained with :func:`explain`.

Raw rule records (for example loaded from JSON) are validated and converted by
:func:`parse_rules`; malformed records raise :class:`PolicyError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

Scalar = Union[str, int, float, bool]

EFFECTS = ("allow", "deny")
OPERATORS = ("eq", "ne", "in", "not_in", "exists", "lt", "le", "gt", "ge")
_ORDERING_OPERATORS = frozenset({"lt", "le", "gt", "ge"})
_RULE_KEYS = frozenset({"id", "effect", "when"})
_CONDITION_KEYS = frozenset({"attribute", "op", "value"})


class PolicyError(ValueError):
    """Raised for malformed rules, conditions or attributes."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float, bool))


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{label} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute.

    ``value`` must be a scalar for comparison operators, a non-empty tuple of
    scalars for ``in``/``not_in``, a number for ordering operators, and a bool
    for ``exists`` (``True`` means the attribute must be present).
    """

    attribute: str
    op: str
    value: Scalar | tuple[Scalar, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "attribute", _require_name(self.attribute, "condition attribute"))
        if self.op not in OPERATORS:
            raise PolicyError(f"unknown operator {self.op!r}; expected one of {', '.join(OPERATORS)}")
        if self.op in ("in", "not_in"):
            if not isinstance(self.value, (list, tuple)) or not self.value:
                raise PolicyError(f"operator {self.op!r} requires a non-empty list of values")
            if not all(_is_scalar(item) for item in self.value):
                raise PolicyError(f"operator {self.op!r} values must be scalars")
            object.__setattr__(self, "value", tuple(self.value))
        elif self.op == "exists":
            if not isinstance(self.value, bool):
                raise PolicyError("operator 'exists' requires a boolean value")
        elif self.op in _ORDERING_OPERATORS:
            if not _is_number(self.value):
                raise PolicyError(f"operator {self.op!r} requires a numeric value")
        elif not _is_scalar(self.value):
            raise PolicyError(f"operator {self.op!r} requires a scalar value")

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return whether the condition holds and a human-readable reason."""
        present = self.attribute in attributes
        if self.op == "exists":
            verdict = present is self.value
            state = "present" if present else "absent"
            return verdict, f"{self.attribute} is {state}"
        if not present:
            return False, f"{self.attribute} is absent"
        actual = attributes[self.attribute]
        if self.op in _ORDERING_OPERATORS:
            if not _is_number(actual):
                return False, f"{self.attribute}={actual!r} is not numeric"
            verdict = {
                "lt": actual < self.value,
                "le": actual <= self.value,
                "gt": actual > self.value,
                "ge": actual >= self.value,
            }[self.op]
        elif self.op in ("in", "not_in"):
            member = any(_same(actual, item) for item in self.value)
            verdict = member if self.op == "in" else not member
        else:
            equal = _same(actual, self.value)
            verdict = equal if self.op == "eq" else not equal
        return verdict, f"{self.attribute}={actual!r} {self.op} {self.value!r}"


def _same(left: Scalar, right: Scalar) -> bool:
    """Equality that does not conflate ``True`` with ``1`` or ``False`` with ``0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


@dataclass(frozen=True)
class Rule:
    """An ordered table entry: ``effect`` applies when all conditions hold."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _require_name(self.rule_id, "rule id"))
        if self.effect not in EFFECTS:
            raise PolicyError(f"rule {self.rule_id!r}: effect must be 'allow' or 'deny'")
        if not isinstance(self.conditions, (list, tuple)):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be a sequence")
        if not all(isinstance(condition, Condition) for condition in self.conditions):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be Condition objects")
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class TraceStep:
    """The outcome of examining one rule during evaluation."""

    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The final effect, the deciding rule (``None`` for the default) and the trace."""

    effect: str
    rule_id: str | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Convert raw rule records into validated :class:`Rule` objects.

    Each record needs ``id`` and ``effect`` and may have ``when``, a list of
    ``{"attribute", "op", "value"}`` mappings (``value`` defaults to ``True``
    for ``exists``).  Unknown keys and duplicate rule ids are rejected.
    """
    rules: list[Rule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise PolicyError(f"rule #{index} must be a mapping")
        unknown = sorted(set(record) - _RULE_KEYS, key=str)
        if unknown:
            raise PolicyError(f"rule #{index} has unknown keys: {unknown}")
        when = record.get("when", [])
        if not isinstance(when, (list, tuple)):
            raise PolicyError(f"rule #{index}: 'when' must be a list")
        rule = Rule(
            rule_id=record.get("id"),  # type: ignore[arg-type]
            effect=record.get("effect"),  # type: ignore[arg-type]
            conditions=tuple(_parse_condition(index, raw) for raw in when),
        )
        if rule.rule_id in seen:
            raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
        seen.add(rule.rule_id)
        rules.append(rule)
    return tuple(rules)


def _parse_condition(index: int, raw: object) -> Condition:
    if not isinstance(raw, Mapping):
        raise PolicyError(f"rule #{index}: each condition must be a mapping")
    unknown = sorted(set(raw) - _CONDITION_KEYS, key=str)
    if unknown:
        raise PolicyError(f"rule #{index}: condition has unknown keys: {unknown}")
    op = raw.get("op")
    if "value" not in raw and op != "exists":
        raise PolicyError(f"rule #{index}: condition is missing 'value'")
    return Condition(
        attribute=raw.get("attribute"),  # type: ignore[arg-type]
        op=op,  # type: ignore[arg-type]
        value=raw.get("value", True),  # type: ignore[arg-type]
    )


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        if not isinstance(key, str) or not key.strip():
            raise PolicyError("attribute names must be non-empty strings")
        if not _is_scalar(value):
            raise PolicyError(f"attribute {key!r} must be a str, int, float or bool")
    return attributes


def evaluate(
    rules: Iterable[Rule],
    attributes: Mapping[str, Scalar],
    *,
    default: str = "deny",
) -> Decision:
    """Apply the first rule whose conditions all hold, else ``default``."""
    if default not in EFFECTS:
        raise PolicyError("default must be 'allow' or 'deny'")
    attributes = _validate_attributes(attributes)
    trace: list[TraceStep] = []
    for rule in rules:
        if not isinstance(rule, Rule):
            raise PolicyError("rules must be Rule objects")
        failure = None
        for condition in rule.conditions:
            holds, reason = condition.check(attributes)
            if not holds:
                failure = reason
                break
        if failure is None:
            reason = "no conditions" if not rule.conditions else "all conditions hold"
            trace.append(TraceStep(rule.rule_id, True, reason))
            return Decision(rule.effect, rule.rule_id, tuple(trace))
        trace.append(TraceStep(rule.rule_id, False, failure))
    return Decision(default, None, tuple(trace))


def explain(decision: Decision) -> str:
    """Render a decision and its trace as deterministic plain text."""
    source = f"rule {decision.rule_id}" if decision.rule_id is not None else "default"
    lines = [f"{decision.effect.upper()} by {source}"]
    for step in decision.trace:
        mark = "match" if step.matched else "skip"
        lines.append(f"  [{mark}] {step.rule_id}: {step.reason}")
    return "\n".join(lines) + "\n"

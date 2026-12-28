"""Evaluate ordered allow/deny rule tables against resource attributes.

A :class:`Policy` is an ordered table of :class:`Rule` entries plus a default
effect.  :func:`evaluate` walks the rules in table order and the first rule
whose conditions all hold decides the outcome (first-match semantics).  If no
rule matches, the policy default applies.  The returned :class:`Decision`
carries a trace of every rule that was examined, in order, with the reason each
non-matching rule was skipped, so the outcome can be explained.

A rule with no conditions matches every resource.  Conditions compare a single
attribute with an operator:

* ``eq`` / ``ne`` -- equality with a scalar value;
* ``in`` / ``not_in`` -- membership in a non-empty sequence of scalars;
* ``lt`` / ``le`` / ``gt`` / ``ge`` -- ordering against a number or string;
* ``exists`` -- ``True`` requires the attribute, ``False`` requires its absence.

Every operator except ``exists`` fails when the attribute is missing.  Booleans
never compare equal to numbers, and ordering operators fail (rather than raise)
when the attribute type is incompatible with the rule value.

Raw records (for example parsed JSON) can be turned into validated objects with
:func:`parse_rule` and :func:`parse_policy`; malformed input raises
:class:`PolicyError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Union

Scalar = Union[str, int, float, bool]

_EQUALITY_OPS = frozenset({"eq", "ne"})
_MEMBERSHIP_OPS = frozenset({"in", "not_in"})
_ORDERING_OPS = frozenset({"lt", "le", "gt", "ge"})
OPERATORS = frozenset(_EQUALITY_OPS | _MEMBERSHIP_OPS | _ORDERING_OPS | {"exists"})

_RULE_KEYS = frozenset({"id", "effect", "conditions"})
_CONDITION_KEYS = frozenset({"attribute", "op", "value"})


class PolicyError(ValueError):
    """Raised for malformed rules, policies, or attribute maps."""


class Effect(str, Enum):
    """Outcome of a rule or policy."""

    ALLOW = "allow"
    DENY = "deny"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_scalar(value: object, where: str) -> None:
    if isinstance(value, (str, int)):  # bool is an int subclass
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise PolicyError(f"{where} must be a finite number, got {value!r}")
    raise PolicyError(f"{where} must be a str, int, float or bool, got {type(value).__name__}")


def _validate_name(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{where} must be a non-empty string")
    if value != value.strip():
        raise PolicyError(f"{where} must not have surrounding whitespace: {value!r}")
    return value


def _equal(left: Scalar, right: Scalar) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    return left == right


def _comparable(left: Scalar, right: Scalar) -> bool:
    if _is_number(left) and _is_number(right):
        return True
    return isinstance(left, str) and isinstance(right, str)


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute."""

    attribute: str
    op: str
    value: Scalar | tuple[Scalar, ...]

    def __post_init__(self) -> None:
        _validate_name(self.attribute, "condition attribute")
        if self.op not in OPERATORS:
            raise PolicyError(
                f"unknown operator {self.op!r}; expected one of {', '.join(sorted(OPERATORS))}"
            )
        where = f"value for {self.attribute!r} {self.op}"
        if self.op == "exists":
            if not isinstance(self.value, bool):
                raise PolicyError(f"{where} must be a bool")
        elif self.op in _MEMBERSHIP_OPS:
            if not isinstance(self.value, (list, tuple)) or not self.value:
                raise PolicyError(f"{where} must be a non-empty list or tuple")
            for item in self.value:
                _validate_scalar(item, f"{where} item")
            object.__setattr__(self, "value", tuple(self.value))
        elif self.op in _ORDERING_OPS:
            if not (_is_number(self.value) or isinstance(self.value, str)):
                raise PolicyError(f"{where} must be a number or string")
            _validate_scalar(self.value, where)
        else:
            _validate_scalar(self.value, where)

    def check(self, attributes: Mapping[str, Scalar]) -> str | None:
        """Return ``None`` if the condition holds, else a short failure reason."""
        present = self.attribute in attributes
        if self.op == "exists":
            if present is self.value:
                return None
            return f"{self.attribute} is {'missing' if self.value else 'present'}"
        if not present:
            return f"{self.attribute} is missing"
        actual = attributes[self.attribute]
        if self._holds(actual):
            return None
        return f"{self.attribute}={actual!r} fails {self.describe()}"

    def describe(self) -> str:
        """Human-readable form such as ``env eq 'prod'``."""
        return f"{self.attribute} {self.op} {self.value!r}"

    def _holds(self, actual: Scalar) -> bool:
        value = self.value
        if self.op == "eq":
            return _equal(actual, value)  # type: ignore[arg-type]
        if self.op == "ne":
            return not _equal(actual, value)  # type: ignore[arg-type]
        if self.op == "in":
            return any(_equal(actual, item) for item in value)  # type: ignore[union-attr]
        if self.op == "not_in":
            return not any(_equal(actual, item) for item in value)  # type: ignore[union-attr]
        if not _comparable(actual, value):  # type: ignore[arg-type]
            return False
        if self.op == "lt":
            return actual < value  # type: ignore[operator]
        if self.op == "le":
            return actual <= value  # type: ignore[operator]
        if self.op == "gt":
            return actual > value  # type: ignore[operator]
        return actual >= value  # type: ignore[operator]


@dataclass(frozen=True)
class Rule:
    """An entry in the rule table; matches when every condition holds."""

    rule_id: str
    effect: Effect
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.rule_id, "rule_id")
        if not isinstance(self.effect, Effect):
            raise PolicyError(f"rule {self.rule_id!r} effect must be an Effect")
        if not isinstance(self.conditions, (list, tuple)):
            raise PolicyError(f"rule {self.rule_id!r} conditions must be a list or tuple")
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise PolicyError(f"rule {self.rule_id!r} conditions must be Condition objects")
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class Policy:
    """An ordered rule table with a fallback effect; rule ids must be unique."""

    rules: tuple[Rule, ...] = ()
    default: Effect = Effect.DENY

    def __post_init__(self) -> None:
        if not isinstance(self.rules, (list, tuple)):
            raise PolicyError("policy rules must be a list or tuple")
        seen: set[str] = set()
        for rule in self.rules:
            if not isinstance(rule, Rule):
                raise PolicyError("policy rules must be Rule objects")
            if rule.rule_id in seen:
                raise PolicyError(f"duplicate rule_id {rule.rule_id!r}")
            seen.add(rule.rule_id)
        if not isinstance(self.default, Effect):
            raise PolicyError("policy default must be an Effect")
        object.__setattr__(self, "rules", tuple(self.rules))


@dataclass(frozen=True)
class RuleTrace:
    """Outcome of examining one rule; ``reason`` is ``None`` when it matched."""

    rule_id: str
    effect: Effect
    matched: bool
    reason: str | None = None

    def describe(self) -> str:
        if self.matched:
            return f"{self.rule_id} ({self.effect.value}): matched"
        return f"{self.rule_id} ({self.effect.value}): skipped, {self.reason}"


@dataclass(frozen=True)
class Decision:
    """Result of :func:`evaluate`.

    ``trace`` lists the examined rules in table order, ending with the matching
    rule if there was one.  ``matched_rule`` is ``None`` when the default applied.
    """

    effect: Effect
    matched_rule: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect is Effect.ALLOW

    def explain(self) -> str:
        """Multi-line explanation of how the decision was reached."""
        lines = [rule.describe() for rule in self.trace]
        if self.matched_rule is None:
            lines.append(f"no rule matched; default {self.effect.value}")
        else:
            lines.append(f"decision: {self.effect.value} by rule {self.matched_rule}")
        return "\n".join(lines)


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        _validate_name(key, "attribute name")
        _validate_scalar(value, f"attribute {key!r}")
    return attributes


def evaluate(policy: Policy, attributes: Mapping[str, Scalar]) -> Decision:
    """Apply ``policy`` to ``attributes`` using first-match semantics."""
    if not isinstance(policy, Policy):
        raise PolicyError("policy must be a Policy")
    attributes = _validate_attributes(attributes)
    trace: list[RuleTrace] = []
    for rule in policy.rules:
        reason = next(
            (r for r in (c.check(attributes) for c in rule.conditions) if r is not None),
            None,
        )
        if reason is None:
            trace.append(RuleTrace(rule.rule_id, rule.effect, matched=True))
            return Decision(rule.effect, rule.rule_id, tuple(trace))
        trace.append(RuleTrace(rule.rule_id, rule.effect, matched=False, reason=reason))
    return Decision(policy.default, None, tuple(trace))


def parse_effect(value: object) -> Effect:
    """Parse ``"allow"`` or ``"deny"`` (exact, lower-case) into an :class:`Effect`."""
    if isinstance(value, Effect):
        return value
    if isinstance(value, str):
        for effect in Effect:
            if value == effect.value:
                return effect
    raise PolicyError(f"effect must be 'allow' or 'deny', got {value!r}")


def _check_keys(
    record: object, required: frozenset[str], allowed: frozenset[str], what: str
) -> Mapping[str, object]:
    if not isinstance(record, Mapping):
        raise PolicyError(f"{what} must be a mapping")
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise PolicyError(f"{what} has unknown keys: {', '.join(unknown)}")
    missing = sorted(required - set(record))
    if missing:
        raise PolicyError(f"{what} is missing keys: {', '.join(missing)}")
    return record


def parse_condition(record: Mapping[str, object]) -> Condition:
    """Build a :class:`Condition` from ``{"attribute", "op", "value"}``."""
    record = _check_keys(record, _CONDITION_KEYS, _CONDITION_KEYS, "condition")
    return Condition(record["attribute"], record["op"], record["value"])  # type: ignore[arg-type]


def parse_rule(record: Mapping[str, object]) -> Rule:
    """Build a :class:`Rule` from ``{"id", "effect", "conditions"?}``."""
    record = _check_keys(record, frozenset({"id", "effect"}), _RULE_KEYS, "rule")
    conditions = record.get("conditions", ())
    if not isinstance(conditions, (list, tuple)):
        raise PolicyError("rule conditions must be a list or tuple")
    return Rule(
        record["id"],  # type: ignore[arg-type]
        parse_effect(record["effect"]),
        tuple(parse_condition(c) for c in conditions),  # type: ignore[arg-type]
    )


def parse_policy(records: Iterable[Mapping[str, object]], default: Effect | str = Effect.DENY) -> Policy:
    """Build a :class:`Policy` from rule records, preserving their order."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise PolicyError("rule records must be an iterable of mappings")
    rules = []
    for index, record in enumerate(records):
        try:
            rules.append(parse_rule(record))
        except PolicyError as exc:
            raise PolicyError(f"rule #{index}: {exc}") from None
    return Policy(tuple(rules), parse_effect(default))

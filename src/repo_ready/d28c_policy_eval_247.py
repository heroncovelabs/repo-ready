"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-247).  A rule table is an ordered sequence
of rules, each given as a :class:`PolicyRule` or a mapping with:

- ``id``: a unique, non-empty rule identifier, required;
- ``effect``: ``"allow"`` or ``"deny"``, required;
- ``conditions``: a mapping of attribute name to expected value, optional.

An expected value is a scalar (``str``, ``int``, ``bool`` or ``None``), which
must equal the resource attribute, or a non-empty list/tuple of scalars, one
of which must equal it.  ``bool`` and ``int`` never match each other.  A rule
without conditions matches every resource.

:func:`evaluate_policy` walks the rules in order and stops at the first rule
whose conditions all hold; its effect is the decision.  When no rule matches,
the ``default`` effect applies.  Every evaluated rule is recorded in the trace
with the reason it matched or not.  Conditions are checked in sorted attribute
order so the reported reason is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "EFFECTS",
    "Decision",
    "PolicyRule",
    "RuleTrace",
    "evaluate_policy",
    "parse_rules",
]

#: Supported rule effects.
EFFECTS = ("allow", "deny")

Scalar = str | int | bool | None

_RULE_KEYS = frozenset({"id", "effect", "conditions"})


@dataclass(frozen=True)
class PolicyRule:
    """One rule; ``conditions`` holds ``(attribute, allowed values)`` pairs sorted by attribute."""

    id: str
    effect: str
    conditions: tuple[tuple[str, tuple[Scalar, ...]], ...] = field(default=())


@dataclass(frozen=True)
class RuleTrace:
    """Outcome of evaluating one rule against the resource."""

    rule_id: str
    effect: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Final effect, the first matching rule (``None`` for the default) and the trace."""

    effect: str
    rule_id: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"

    def explain(self) -> str:
        """Render the trace as one line per evaluated rule plus the decision."""
        lines = [
            f"{step.rule_id} ({step.effect}): {'match' if step.matched else 'skip'} - {step.reason}"
            for step in self.trace
        ]
        if self.rule_id is None:
            lines.append(f"decision: {self.effect} (default, no rule matched)")
        else:
            lines.append(f"decision: {self.effect} (rule {self.rule_id})")
        return "\n".join(lines)


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int))


def _check_effect(effect: object, where: str) -> str:
    if effect not in EFFECTS:
        raise ValueError(f"{where} must be one of {EFFECTS}, got {effect!r}")
    return effect  # type: ignore[return-value]


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where} must be a non-empty string, got {name!r}")
    return name.strip()


def _parse_conditions(raw: object, rule_id: str) -> tuple[tuple[str, tuple[Scalar, ...]], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(f"rule {rule_id!r}: conditions must be a mapping, got {raw!r}")
    parsed: dict[str, tuple[Scalar, ...]] = {}
    for key, expected in raw.items():
        name = _check_name(key, f"rule {rule_id!r}: condition attribute")
        if name in parsed:
            raise ValueError(f"rule {rule_id!r}: duplicate condition attribute {name!r}")
        if isinstance(expected, (list, tuple)):
            if not expected:
                raise ValueError(f"rule {rule_id!r}: condition {name!r} has no allowed values")
            values = tuple(expected)
        else:
            values = (expected,)
        for value in values:
            if not _is_scalar(value):
                raise ValueError(
                    f"rule {rule_id!r}: condition {name!r} value must be str, int, bool or None, got {value!r}"
                )
        parsed[name] = values
    return tuple(sorted(parsed.items()))


def _parse_rule(record: object, index: int) -> PolicyRule:
    if isinstance(record, PolicyRule):
        rule_id = _check_name(record.id, f"rule #{index} id")
        try:
            raw_conditions = dict(record.conditions)
        except (TypeError, ValueError):
            raise ValueError(f"rule {rule_id!r}: conditions must be (attribute, values) pairs") from None
        conditions = _parse_conditions(raw_conditions, rule_id)
        return PolicyRule(rule_id, _check_effect(record.effect, f"rule {rule_id!r} effect"), conditions)
    if not isinstance(record, Mapping):
        raise ValueError(f"rule #{index} must be a mapping or PolicyRule, got {record!r}")
    unknown = sorted(str(key) for key in record if key not in _RULE_KEYS)
    if unknown:
        raise ValueError(f"rule #{index} has unknown keys: {', '.join(unknown)}")
    rule_id = _check_name(record.get("id"), f"rule #{index} id")
    effect = _check_effect(record.get("effect"), f"rule {rule_id!r} effect")
    return PolicyRule(rule_id, effect, _parse_conditions(record.get("conditions"), rule_id))


def parse_rules(records: Iterable[PolicyRule | Mapping[str, object]]) -> tuple[PolicyRule, ...]:
    """Validate a rule table, preserving its order; rule ids must be unique."""
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("rules must be an iterable of rule records")
    rules: list[PolicyRule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        rule = _parse_rule(record, index)
        if rule.id in seen:
            raise ValueError(f"duplicate rule id {rule.id!r}")
        seen.add(rule.id)
        rules.append(rule)
    return tuple(rules)


def _parse_resource(resource: object) -> dict[str, Scalar]:
    if not isinstance(resource, Mapping):
        raise ValueError(f"resource must be a mapping, got {resource!r}")
    attributes: dict[str, Scalar] = {}
    for key, value in resource.items():
        name = _check_name(key, "resource attribute name")
        if name in attributes:
            raise ValueError(f"duplicate resource attribute {name!r}")
        if not _is_scalar(value):
            raise ValueError(f"resource attribute {name!r} must be str, int, bool or None, got {value!r}")
        attributes[name] = value
    return attributes


def _same(left: Scalar, right: Scalar) -> bool:
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _match(rule: PolicyRule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    if not rule.conditions:
        return True, "no conditions"
    for name, allowed in rule.conditions:
        if name not in attributes:
            return False, f"attribute {name!r} is missing"
        actual = attributes[name]
        if not any(_same(actual, value) for value in allowed):
            expected = repr(allowed[0]) if len(allowed) == 1 else f"one of {list(allowed)!r}"
            return False, f"{name}={actual!r} does not equal {expected}"
    return True, "all conditions hold: " + ", ".join(name for name, _ in rule.conditions)


def evaluate_policy(
    rules: Iterable[PolicyRule | Mapping[str, object]],
    resource: Mapping[str, object],
    *,
    default: str = "deny",
) -> Decision:
    """Return the first-match decision for ``resource`` with a trace of evaluated rules."""
    default_effect = _check_effect(default, "default")
    table = parse_rules(rules)
    attributes = _parse_resource(resource)
    trace: list[RuleTrace] = []
    for rule in table:
        matched, reason = _match(rule, attributes)
        trace.append(RuleTrace(rule.id, rule.effect, matched, reason))
        if matched:
            return Decision(rule.effect, rule.id, tuple(trace))
    return Decision(default_effect, None, tuple(trace))

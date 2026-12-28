"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library.  A rule table is an ordered sequence of mappings with:

- ``name``: a unique, non-empty rule identifier, required;
- ``effect``: ``"allow"`` or ``"deny"``, required;
- ``when``: a mapping of attribute name to the expected value, optional.
  An expected value is a scalar (``str``, ``int`` or ``bool``) matched by
  equality, or a non-empty list/tuple of scalars matched by membership.
  A rule without conditions matches every resource.

:func:`evaluate_policy` walks the rules in table order and stops at the first
rule whose conditions all hold; its effect is the decision.  When no rule
matches, the ``default`` effect applies.  The returned :class:`PolicyDecision`
carries a trace of every rule examined, so the outcome can be explained.

Values are compared strictly: ``True`` does not match ``1`` and ``"1"`` does
not match ``1``.  Conditions are checked in sorted attribute order, so traces
are deterministic regardless of mapping insertion order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "EFFECTS",
    "PolicyDecision",
    "PolicyRule",
    "TraceStep",
    "evaluate_policy",
    "parse_rules",
]

#: Effects a rule (or the default) may have.
EFFECTS = ("allow", "deny")

Scalar = str | int | bool

_RULE_KEYS = frozenset({"name", "effect", "when"})


@dataclass(frozen=True)
class PolicyRule:
    """One validated rule; ``conditions`` is sorted by attribute name."""

    name: str
    effect: str
    conditions: tuple[tuple[str, tuple[Scalar, ...]], ...] = ()


@dataclass(frozen=True)
class TraceStep:
    """The outcome of checking one rule during evaluation."""

    index: int
    rule: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class PolicyDecision:
    """The final effect, the rule that produced it and the evaluation trace."""

    effect: str
    matched_rule: str | None
    matched_index: int | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"

    def explain(self) -> str:
        """Render the trace as one line per examined rule plus a verdict."""
        lines = [
            f"{step.index}. {step.rule}: {'match' if step.matched else 'skip'} ({step.reason})"
            for step in self.trace
        ]
        if self.matched_rule is None:
            lines.append(f"=> {self.effect} (default, no rule matched)")
        else:
            lines.append(f"=> {self.effect} (rule {self.matched_rule!r})")
        return "\n".join(lines)


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, bool))


def _same(left: Scalar, right: Scalar) -> bool:
    return type(left) is type(right) and left == right


def _check_effect(value: object, field: str) -> str:
    if not isinstance(value, str) or value not in EFFECTS:
        raise ValueError(f"{field} must be one of {EFFECTS}, got {value!r}")
    return value


def _check_attribute_name(key: object, field: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{field} attribute names must be non-empty strings, got {key!r}")
    return key


def _parse_expected(value: object, field: str) -> tuple[Scalar, ...]:
    if _is_scalar(value):
        return (value,)  # type: ignore[return-value]
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{field} must not be an empty list")
        for item in value:
            if not _is_scalar(item):
                raise ValueError(f"{field} values must be str, int or bool, got {item!r}")
        return tuple(value)
    raise ValueError(f"{field} must be a str, int, bool or list of them, got {value!r}")


def _parse_rule(record: object, position: int) -> PolicyRule:
    if not isinstance(record, Mapping):
        raise ValueError(f"rule {position} must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _RULE_KEYS)
    if unknown:
        raise ValueError(f"rule {position} has unknown keys: {', '.join(unknown)}")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"rule {position} needs a non-empty string name, got {name!r}")
    name = name.strip()
    effect = _check_effect(record.get("effect"), f"rule {name!r} effect")
    when = record.get("when", {})
    if not isinstance(when, Mapping):
        raise ValueError(f"rule {name!r} 'when' must be a mapping, got {type(when).__name__}")
    conditions = []
    for key, expected in when.items():
        attribute = _check_attribute_name(key, f"rule {name!r}")
        conditions.append((attribute, _parse_expected(expected, f"rule {name!r} condition {attribute!r}")))
    conditions.sort(key=lambda condition: condition[0])
    return PolicyRule(name=name, effect=effect, conditions=tuple(conditions))


def parse_rules(records: Iterable[object]) -> tuple[PolicyRule, ...]:
    """Validate rule mappings, preserving table order; names must be unique.

    Already-built :class:`PolicyRule` instances are accepted as they are.
    """
    rules: list[PolicyRule] = []
    seen: set[str] = set()
    for position, record in enumerate(records):
        rule = record if isinstance(record, PolicyRule) else _parse_rule(record, position)
        if rule.name in seen:
            raise ValueError(f"duplicate rule name {rule.name!r}")
        seen.add(rule.name)
        rules.append(rule)
    return tuple(rules)


def _check_attributes(attributes: object) -> dict[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise ValueError(f"attributes must be a mapping, got {type(attributes).__name__}")
    checked: dict[str, Scalar] = {}
    for key, value in attributes.items():
        attribute = _check_attribute_name(key, "resource")
        if not _is_scalar(value):
            raise ValueError(f"attribute {attribute!r} must be a str, int or bool, got {value!r}")
        checked[attribute] = value
    return checked


def _match(rule: PolicyRule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    for attribute, expected in rule.conditions:
        if attribute not in attributes:
            return False, f"attribute {attribute!r} is missing"
        actual = attributes[attribute]
        if not any(_same(actual, option) for option in expected):
            wanted = repr(expected[0]) if len(expected) == 1 else f"one of {list(expected)!r}"
            return False, f"{attribute}={actual!r}, expected {wanted}"
    if not rule.conditions:
        return True, "no conditions"
    return True, f"all {len(rule.conditions)} condition(s) hold"


def evaluate_policy(
    rules: Iterable[PolicyRule | Mapping[str, object]],
    attributes: Mapping[str, Scalar],
    *,
    default: str = "deny",
) -> PolicyDecision:
    """Return the effect of the first matching rule, or ``default`` if none match.

    ``rules`` may be :class:`PolicyRule` instances or raw mappings, which are
    validated with :func:`parse_rules`.
    """
    default = _check_effect(default, "default")
    table = parse_rules(rules)
    resource = _check_attributes(attributes)
    trace: list[TraceStep] = []
    for index, rule in enumerate(table):
        matched, reason = _match(rule, resource)
        trace.append(TraceStep(index=index, rule=rule.name, matched=matched, reason=reason))
        if matched:
            return PolicyDecision(rule.effect, rule.name, index, tuple(trace))
    return PolicyDecision(default, None, None, tuple(trace))

"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-027).  :func:`parse_rules` turns raw rule
records into validated :class:`Rule` objects.  Each record is a mapping with:

- ``name``: unique, non-empty rule name, required;
- ``effect``: ``"allow"`` or ``"deny"``, required;
- ``when``: mapping of attribute name to an accepted string value or a
  non-empty list of accepted values, optional.  A rule without conditions
  matches every resource.

:func:`evaluate_policy` walks the rules in table order and stops at the first
rule whose conditions all hold.  The resulting :class:`Decision` carries a
:class:`TraceStep` for every rule inspected, explaining why it did or did not
match.  When no rule matches, the caller-supplied default effect applies.

Conditions are checked in attribute-name order, so traces and explanations
are deterministic for the same inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "EFFECTS",
    "Decision",
    "Rule",
    "TraceStep",
    "evaluate_policy",
    "parse_rules",
]

#: Effects a rule (or the default) may carry.
EFFECTS = ("allow", "deny")

_RECORD_KEYS = frozenset({"name", "effect", "when"})


@dataclass(frozen=True)
class Rule:
    """One row of the rule table; ``conditions`` is sorted by attribute."""

    name: str
    effect: str
    conditions: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class TraceStep:
    """Outcome of checking one rule against the resource attributes."""

    index: int
    rule: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Final effect, the first matching rule (if any) and the full trace."""

    effect: str
    rule: str | None
    index: int | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"

    def explain(self) -> str:
        """Return a one-line, human-readable explanation of the decision."""
        if self.rule is None:
            return f"{self.effect}: no rule matched; default effect applied"
        return f"{self.effect}: rule #{self.index} '{self.rule}' matched first"


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _require_effect(value: object, what: str) -> str:
    if value not in EFFECTS:
        raise ValueError(f"{what} must be one of {EFFECTS}, got {value!r}")
    return value  # type: ignore[return-value]


def _parse_conditions(
    raw: object, where: str
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: 'when' must be a mapping")
    conditions = []
    for attribute, accepted in raw.items():
        _require_name(attribute, f"{where}: condition attribute")
        if isinstance(accepted, str):
            values: tuple[str, ...] = (accepted,)
        elif isinstance(accepted, (list, tuple)):
            if not accepted:
                raise ValueError(
                    f"{where}: condition {attribute!r} needs at least one value"
                )
            if not all(isinstance(item, str) for item in accepted):
                raise ValueError(
                    f"{where}: condition {attribute!r} values must be strings"
                )
            values = tuple(dict.fromkeys(accepted))
        else:
            raise ValueError(
                f"{where}: condition {attribute!r} must be a string or list of strings"
            )
        conditions.append((attribute, values))
    return tuple(sorted(conditions))


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Validate raw rule records and return them as :class:`Rule` objects.

    Table order is preserved.  Raises :class:`ValueError` on malformed
    records, unknown keys, bad effects or duplicate rule names.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")
    rules: list[Rule] = []
    seen: set[str] = set()
    for position, record in enumerate(records):
        where = f"rule #{position}"
        if not isinstance(record, Mapping):
            raise ValueError(f"{where} must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}")
        name = _require_name(record.get("name"), f"{where}: 'name'")
        if name in seen:
            raise ValueError(f"{where}: duplicate rule name {name!r}")
        seen.add(name)
        effect = _require_effect(record.get("effect"), f"{where}: 'effect'")
        conditions = _parse_conditions(record.get("when"), where)
        rules.append(Rule(name=name, effect=effect, conditions=conditions))
    return tuple(rules)


def _validate_attributes(attributes: object) -> Mapping[str, str]:
    if not isinstance(attributes, Mapping):
        raise ValueError("attributes must be a mapping")
    for key, value in attributes.items():
        _require_name(key, "attribute name")
        if not isinstance(value, str):
            raise ValueError(f"attribute {key!r} must have a string value")
    return attributes


def _check_rule(rule: Rule, attributes: Mapping[str, str]) -> tuple[bool, str]:
    for attribute, accepted in rule.conditions:
        if attribute not in attributes:
            return False, f"attribute {attribute!r} is missing"
        actual = attributes[attribute]
        if actual not in accepted:
            return False, (
                f"attribute {attribute!r} is {actual!r}, expected one of {list(accepted)}"
            )
    if not rule.conditions:
        return True, "rule has no conditions"
    return True, "all conditions satisfied"


def evaluate_policy(
    rules: Iterable[Rule],
    attributes: Mapping[str, str],
    *,
    default: str = "deny",
) -> Decision:
    """Return the effect of the first rule matching ``attributes``.

    ``default`` applies when no rule matches, including an empty table.
    """
    _require_effect(default, "default")
    checked = _validate_attributes(attributes)
    trace: list[TraceStep] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise ValueError(f"rules[{index}] must be a Rule")
        matched, reason = _check_rule(rule, checked)
        trace.append(TraceStep(index=index, rule=rule.name, matched=matched, reason=reason))
        if matched:
            return Decision(effect=rule.effect, rule=rule.name, index=index, trace=tuple(trace))
    return Decision(effect=default, rule=None, index=None, trace=tuple(trace))

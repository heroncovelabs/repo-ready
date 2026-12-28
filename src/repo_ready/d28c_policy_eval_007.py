"""Ordered allow/deny rule evaluation with first-match trace (variant d28c-007).

Rule record format::

    {"id": "r1", "effect": "allow" | "deny", "when": {"attr": value | [values]}}

``when`` maps attribute names to a scalar (str, int, bool) or a non-empty list
of scalars (any-of). All conditions must hold (AND). An empty ``when`` matches
everything. A missing attribute never matches. Rules are tried in order and the
first match decides; if none matches the default effect (deny) applies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

EFFECTS = ("allow", "deny")
_RULE_KEYS = frozenset({"id", "effect", "when"})

Scalar = str | int | bool


class PolicyError(ValueError):
    """Raised for malformed rules, attributes or arguments."""


@dataclass(frozen=True)
class Rule:
    rule_id: str
    effect: str
    conditions: tuple[tuple[str, tuple[Scalar, ...]], ...] = ()


@dataclass(frozen=True)
class TraceEntry:
    index: int
    rule_id: str
    effect: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    effect: str
    allowed: bool
    rule_id: str | None
    rule_index: int | None
    trace: tuple[TraceEntry, ...]


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, bool))


def _key(value: Scalar) -> tuple[str, Scalar]:
    return (type(value).__name__, value)


def _check_effect(effect: object, what: str) -> str:
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise PolicyError(f"{what}: effect must be one of {list(EFFECTS)}, got {effect!r}")
    return effect


def parse_rule(record: object, position: int = 0) -> Rule:
    """Validate one rule record and return a Rule (fail-closed)."""
    if not isinstance(record, Mapping):
        raise PolicyError(f"rule[{position}]: record must be a mapping")
    unknown = sorted(str(k) for k in record if k not in _RULE_KEYS)
    if unknown:
        raise PolicyError(f"rule[{position}]: unknown keys {unknown}")
    rid = record.get("id")
    if not isinstance(rid, str) or not rid.strip() or rid != rid.strip():
        raise PolicyError(f"rule[{position}]: id must be a non-empty trimmed string")
    effect = _check_effect(record.get("effect"), f"rule[{position}]")
    when = record.get("when", {})
    if not isinstance(when, Mapping):
        raise PolicyError(f"rule[{position}]: when must be a mapping")
    conditions: list[tuple[str, tuple[Scalar, ...]]] = []
    for attr in when:
        if not isinstance(attr, str) or not attr.strip():
            raise PolicyError(f"rule[{position}]: attribute names must be non-empty strings")
        raw = when[attr]
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        if not values:
            raise PolicyError(f"rule[{position}]: empty value list for {attr!r}")
        for v in values:
            if not _is_scalar(v):
                raise PolicyError(f"rule[{position}]: invalid value {v!r} for {attr!r}")
        conditions.append((attr, tuple(values)))
    conditions.sort(key=lambda c: c[0])
    return Rule(rid, effect, tuple(conditions))


def parse_rules(records: Iterable[object]) -> list[Rule]:
    """Validate an ordered rule table; order is preserved, ids must be unique."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise PolicyError("rules must be an iterable of records")
    rules = [parse_rule(r, i) for i, r in enumerate(records)]
    seen: set[str] = set()
    for rule in rules:
        if rule.rule_id in seen:
            raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
        seen.add(rule.rule_id)
    return rules


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for k, v in attributes.items():
        if not isinstance(k, str) or not k.strip():
            raise PolicyError("attribute names must be non-empty strings")
        if not _is_scalar(v):
            raise PolicyError(f"invalid value {v!r} for attribute {k!r}")
    return attributes  # type: ignore[return-value]


def _match(rule: Rule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    for attr, allowed in rule.conditions:
        if attr not in attributes:
            return False, f"attribute {attr!r} missing"
        actual = attributes[attr]
        if _key(actual) not in {_key(v) for v in allowed}:
            return False, f"{attr!r}={actual!r} not in {list(allowed)!r}"
    if not rule.conditions:
        return True, "no conditions (catch-all)"
    return True, "all conditions satisfied"


def evaluate(
    rules: Iterable[Rule | Mapping[str, Any]],
    attributes: Mapping[str, Scalar],
    *,
    default: str = "deny",
) -> Decision:
    """Evaluate rules in order against attributes; the first match wins."""
    _check_effect(default, "default")
    attrs = _validate_attributes(attributes)
    parsed: list[Rule] = []
    for i, r in enumerate(rules):
        parsed.append(r if isinstance(r, Rule) else parse_rule(r, i))
    ids = [r.rule_id for r in parsed]
    if len(set(ids)) != len(ids):
        raise PolicyError("duplicate rule id in rule table")
    trace: list[TraceEntry] = []
    for i, rule in enumerate(parsed):
        matched, reason = _match(rule, attrs)
        trace.append(TraceEntry(i, rule.rule_id, rule.effect, matched, reason))
        if matched:
            return Decision(rule.effect, rule.effect == "allow", rule.rule_id, i, tuple(trace))
    return Decision(default, default == "allow", None, None, tuple(trace))


def render_trace(decision: Decision) -> str:
    """Deterministic plain-text explanation of a decision."""
    lines = []
    for t in decision.trace:
        mark = "MATCH" if t.matched else "skip"
        lines.append(f"{t.index}. [{mark}] {t.rule_id} ({t.effect}): {t.reason}")
    if decision.rule_id is None:
        lines.append(f"Result: {decision.effect} (default, no rule matched)")
    else:
        lines.append(f"Result: {decision.effect} (rule {decision.rule_id})")
    return "\n".join(lines) + "\n"

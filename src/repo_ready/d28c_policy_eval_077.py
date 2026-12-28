"""Ordered allow/deny policy evaluation with first-match trace explanations.

A policy is an ordered sequence of :class:`Rule` objects.  Each rule has an
effect (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition` objects
that must all hold (logical AND).  A rule without conditions is a catch-all.

:func:`evaluate` walks the rules in order and stops at the first rule whose
conditions all match; its effect is the decision.  When no rule matches, the
default effect is used.  The returned :class:`Decision` carries a trace with
one :class:`TraceStep` per rule that was examined, in rule order, so the
outcome can be explained with :func:`explain`.

Semantics:

* A condition on an attribute that is absent from the resource never matches.
* ``eq``/``ne`` compare with ``==``; ``in``/``not_in`` test membership against
  a tuple, list, set or frozenset using ``==`` (so unhashable attributes work).
* Invalid rules, conditions, attributes or records raise
  :class:`PolicyEvalError`, a subclass of :class:`ValueError`.

Only the standard library is used.  Output is deterministic for identical
input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "Decision",
    "PolicyEvalError",
    "Rule",
    "TraceStep",
    "evaluate",
    "explain",
    "parse_rules",
]

ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)
OPERATORS = ("eq", "ne", "in", "not_in")
_COLLECTION_OPERATORS = ("in", "not_in")
_COLLECTION_TYPES = (tuple, list, set, frozenset)
_RECORD_KEYS = ("id", "effect", "when")
_CONDITION_KEYS = ("attribute", "operator", "value")


class PolicyEvalError(ValueError):
    """Raised when a rule, condition, attribute mapping or record is malformed."""


def _require_name(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PolicyEvalError(f"{field_name} must be a non-empty string")


def _require_effect(value: object, field_name: str) -> None:
    if value not in EFFECTS:
        raise PolicyEvalError(f"{field_name} must be one of {EFFECTS}, got {value!r}")


@dataclass(frozen=True)
class Condition:
    """Compare one resource attribute against an expected value."""

    attribute: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        _require_name(self.attribute, "attribute")
        if self.operator not in OPERATORS:
            raise PolicyEvalError(
                f"operator must be one of {OPERATORS}, got {self.operator!r}"
            )
        if self.operator in _COLLECTION_OPERATORS and not isinstance(
            self.value, _COLLECTION_TYPES
        ):
            raise PolicyEvalError(
                f"operator {self.operator!r} requires a tuple, list, set or frozenset value"
            )

    def check(self, attributes: Mapping[str, Any]) -> tuple[bool, str]:
        """Return ``(matched, reason)`` for this condition against ``attributes``."""
        if self.attribute not in attributes:
            return False, f"{self.attribute} missing -> no match"
        actual = attributes[self.attribute]
        if self.operator == "eq":
            matched = actual == self.value
        elif self.operator == "ne":
            matched = actual != self.value
        else:
            found = any(actual == item for item in self.value)
            matched = found if self.operator == "in" else not found
        verdict = "match" if matched else "no match"
        return matched, (
            f"{self.attribute}={actual!r} {self.operator} {self.value!r} -> {verdict}"
        )


@dataclass(frozen=True)
class Rule:
    """An allow or deny rule that applies when all of its conditions match."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _require_name(self.rule_id, "rule_id")
        _require_effect(self.effect, "effect")
        if not isinstance(self.conditions, (tuple, list)):
            raise PolicyEvalError("conditions must be a tuple of Condition objects")
        for condition in self.conditions:
            if not isinstance(condition, Condition):
                raise PolicyEvalError(
                    f"conditions must contain Condition objects, got {type(condition).__name__}"
                )
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class TraceStep:
    """The outcome of examining one rule during evaluation."""

    rule_id: str
    effect: str
    matched: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    """The result of evaluating a policy against one resource.

    ``rule_id`` is ``None`` when the default effect was applied.  ``trace``
    holds the steps for every rule examined, in rule order, ending with the
    matching rule when there is one.
    """

    effect: str
    rule_id: str | None
    trace: tuple[TraceStep, ...]

    @property
    def used_default(self) -> bool:
        """True when no rule matched and the default effect was applied."""
        return self.rule_id is None


def evaluate(
    rules: Sequence[Rule],
    attributes: Mapping[str, Any],
    default: str = DENY,
) -> Decision:
    """Return the decision of the first matching rule, or ``default``.

    Raises :class:`PolicyEvalError` for a non-sequence of rules, a non-Rule
    entry, duplicate rule ids, a non-mapping or non-string-keyed attributes
    value, or an invalid default effect.
    """
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PolicyEvalError("rules must be a sequence of Rule objects")
    _require_effect(default, "default")
    if not isinstance(attributes, Mapping):
        raise PolicyEvalError("attributes must be a mapping")
    for key in attributes:
        _require_name(key, "attribute name")

    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise PolicyEvalError(f"rules must contain Rule objects, got {type(rule).__name__}")
        if rule.rule_id in seen:
            raise PolicyEvalError(f"duplicate rule_id: {rule.rule_id!r}")
        seen.add(rule.rule_id)

    trace: list[TraceStep] = []
    for rule in rules:
        reasons: list[str] = []
        matched = True
        for condition in rule.conditions:
            ok, reason = condition.check(attributes)
            reasons.append(reason)
            matched = matched and ok
        trace.append(TraceStep(rule.rule_id, rule.effect, matched, tuple(reasons)))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default, None, tuple(trace))


def explain(decision: Decision) -> str:
    """Render a decision and its trace as deterministic, human-readable text."""
    lines: list[str] = []
    for step in decision.trace:
        verdict = "MATCH" if step.matched else "skip"
        lines.append(f"{step.rule_id} ({step.effect}): {verdict}")
        lines.extend(f"  - {reason}" for reason in step.reasons)
    source = decision.rule_id if decision.rule_id is not None else "default"
    lines.append(f"decision: {decision.effect} by {source}")
    return "\n".join(lines)


def _record_mapping(record: object, what: str, keys: tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise PolicyEvalError(f"{what} must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in keys)
    if unknown:
        raise PolicyEvalError(f"{what} has unknown keys: {', '.join(unknown)}")
    missing = [key for key in keys if key not in record]
    if missing:
        raise PolicyEvalError(f"{what} is missing keys: {', '.join(missing)}")
    return record


def parse_rules(records: Sequence[Mapping[str, Any]]) -> tuple[Rule, ...]:
    """Build rules from plain records of the form::

        {"id": "r1", "effect": "allow",
         "when": [{"attribute": "env", "operator": "eq", "value": "prod"}]}

    ``when`` is required; use an empty list for a catch-all rule.  Unknown or
    missing keys are rejected.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise PolicyEvalError("records must be a sequence of mappings")
    parsed: list[Rule] = []
    for record in records:
        data = _record_mapping(record, "rule record", _RECORD_KEYS)
        when = data["when"]
        if isinstance(when, (str, bytes)) or not isinstance(when, Sequence):
            raise PolicyEvalError("rule 'when' must be a sequence of condition records")
        conditions = tuple(
            Condition(
                attribute=c["attribute"],
                operator=c["operator"],
                value=c["value"],
            )
            for c in (
                _record_mapping(item, "condition record", _CONDITION_KEYS) for item in when
            )
        )
        parsed.append(Rule(rule_id=data["id"], effect=data["effect"], conditions=conditions))
    return tuple(parsed)

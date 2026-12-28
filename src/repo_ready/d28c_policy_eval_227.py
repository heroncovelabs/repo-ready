"""Evaluate ordered allow/deny rule tables against resource attributes.

A rule table is an ordered sequence of rules.  Each rule has an ``id``, an
``effect`` (``"allow"`` or ``"deny"``) and optional ``when`` conditions that
map attribute names to the exact value the resource must carry.  A rule with
no conditions is a catch-all.

:func:`evaluate` walks the table in order and stops at the first rule whose
conditions all hold; that rule's effect is the decision.  When no rule
matches, the caller-supplied default effect applies.  The returned
:class:`Decision` carries a trace with one entry per rule examined, each
explaining why the rule did or did not match, so the outcome is auditable.

Attribute and condition values are strings, integers or booleans and compare
by exact type and value, so ``True`` never matches ``1``.  Conditions are
checked in sorted attribute order, making traces deterministic.  Malformed
input raises :class:`PolicyEvalError`.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "EFFECTS",
    "Decision",
    "PolicyEvalError",
    "Rule",
    "RuleTrace",
    "evaluate",
    "parse_rules",
]

ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)

Scalar = str | int | bool

_RECORD_KEYS = frozenset({"id", "effect", "when"})
_REQUIRED_KEYS = ("effect", "id")


class PolicyEvalError(ValueError):
    """Raised when a rule table or attribute set is malformed."""


@dataclass(frozen=True)
class Rule:
    """One row of a rule table; ``conditions`` is sorted by attribute name."""

    rule_id: str
    effect: str
    conditions: tuple[tuple[str, Scalar], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise PolicyEvalError("rule id must be a non-empty string")
        where = f"rule {self.rule_id!r}"
        _check_effect(self.effect, where)
        if not isinstance(self.conditions, tuple):
            raise PolicyEvalError(f"{where}: conditions must be a tuple of pairs")
        names: list[str] = []
        for pair in self.conditions:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise PolicyEvalError(f"{where}: each condition must be a (name, value) pair")
            name, value = pair
            _check_name(name, where)
            _check_value(value, f"{where} condition {name!r}")
            names.append(name)
        if names != sorted(set(names)):
            raise PolicyEvalError(f"{where}: condition names must be unique and sorted")


@dataclass(frozen=True)
class RuleTrace:
    """Why one examined rule did or did not match."""

    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Outcome of evaluating a rule table; ``rule_id`` is ``None`` on default."""

    effect: str
    rule_id: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == ALLOW

    def explain(self) -> str:
        """Render the trace and decision as deterministic text lines."""
        lines = [
            f"{entry.rule_id}: {'match' if entry.matched else 'skip'} ({entry.reason})"
            for entry in self.trace
        ]
        source = f"rule {self.rule_id!r}" if self.rule_id is not None else "default"
        lines.append(f"decision: {self.effect} by {source}")
        return "\n".join(lines)


def parse_rules(records: Sequence[Mapping[str, Any]]) -> tuple[Rule, ...]:
    """Build an ordered rule table from plain records.

    Each record holds ``id`` and ``effect`` and an optional ``when`` mapping.
    Unknown keys and duplicate ids are errors.  An empty sequence yields an
    empty table.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise PolicyEvalError("rules must be a sequence of records")
    rules: list[Rule] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"rule #{index}"
        if not isinstance(record, Mapping):
            raise PolicyEvalError(f"{where}: record must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise PolicyEvalError(f"{where}: unknown keys {unknown}")
        missing = [key for key in _REQUIRED_KEYS if key not in record]
        if missing:
            raise PolicyEvalError(f"{where}: missing keys {missing}")
        when = record.get("when", {})
        if not isinstance(when, Mapping):
            raise PolicyEvalError(f"{where}: 'when' must be a mapping")
        for name in when:
            _check_name(name, where)
        try:
            rule = Rule(record["id"], record["effect"], tuple(sorted(when.items())))
        except PolicyEvalError as exc:
            raise PolicyEvalError(f"{where}: {exc}") from None
        if rule.rule_id in seen:
            raise PolicyEvalError(f"{where}: duplicate rule id {rule.rule_id!r}")
        seen.add(rule.rule_id)
        rules.append(rule)
    return tuple(rules)


def evaluate(
    rules: Sequence[Rule],
    attributes: Mapping[str, Scalar],
    default: str = DENY,
) -> Decision:
    """Apply the first rule whose conditions all hold, else ``default``."""
    _check_effect(default, "default")
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PolicyEvalError("rules must be a sequence of Rule objects")
    for index, rule in enumerate(rules):
        if not isinstance(rule, Rule):
            raise PolicyEvalError(f"rule #{index}: expected a Rule")
    if not isinstance(attributes, Mapping):
        raise PolicyEvalError("attributes must be a mapping")
    for name, value in attributes.items():
        _check_name(name, "attributes")
        _check_value(value, f"attribute {name!r}")

    trace: list[RuleTrace] = []
    for rule in rules:
        mismatch = _first_mismatch(rule, attributes)
        if mismatch is None:
            trace.append(RuleTrace(rule.rule_id, True, _match_reason(rule)))
            return Decision(rule.effect, rule.rule_id, tuple(trace))
        trace.append(RuleTrace(rule.rule_id, False, mismatch))
    return Decision(default, None, tuple(trace))


def _first_mismatch(rule: Rule, attributes: Mapping[str, Scalar]) -> str | None:
    for name, expected in rule.conditions:
        if name not in attributes:
            return f"attribute {name!r} is missing"
        actual = attributes[name]
        if type(actual) is not type(expected) or actual != expected:
            return f"attribute {name!r} is {actual!r}, expected {expected!r}"
    return None


def _match_reason(rule: Rule) -> str:
    count = len(rule.conditions)
    if count == 0:
        return "catch-all rule"
    return f"all {count} condition{'s' if count != 1 else ''} matched"


def _check_effect(effect: object, where: str) -> None:
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise PolicyEvalError(f"{where}: effect must be one of {list(EFFECTS)}, got {effect!r}")


def _check_name(name: object, where: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise PolicyEvalError(f"{where}: attribute names must be non-empty strings")


def _check_value(value: object, where: str) -> None:
    if not isinstance(value, (str, int)):
        raise PolicyEvalError(f"{where}: value must be a string, integer or boolean")

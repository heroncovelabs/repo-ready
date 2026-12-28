"""Ordered allow/deny policy evaluation with first-match traces (d28c-017)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

VARIANT = "d28c-017"
ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)
DEFAULT_EFFECT = DENY
_RECORD_KEYS = frozenset({"id", "effect", "match"})


class PolicyError(ValueError):
    """Raised for any malformed rule, record or attribute input."""


def _check_name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise PolicyError(f"{what} must be a non-empty string without surrounding whitespace")
    return value


def _check_scalar(value: Any, what: str) -> None:
    if not isinstance(value, (str, int, bool)):
        raise PolicyError(f"{what} must be a str, int or bool")


@dataclass(frozen=True)
class Rule:
    """A rule: all (attribute, value) pairs in ``match`` must equal the resource's.

    An empty ``match`` matches every resource (catch-all).
    """

    rule_id: str
    effect: str
    match: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.rule_id, "rule id")
        if self.effect not in EFFECTS:
            raise PolicyError(f"rule {self.rule_id!r}: effect must be 'allow' or 'deny'")
        if not isinstance(self.match, tuple):
            raise PolicyError(f"rule {self.rule_id!r}: match must be a tuple of pairs")
        seen: set[str] = set()
        for pair in self.match:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise PolicyError(f"rule {self.rule_id!r}: match items must be (key, value) pairs")
            key, value = pair
            _check_name(key, f"rule {self.rule_id!r}: match key")
            _check_scalar(value, f"rule {self.rule_id!r}: match value for {key!r}")
            if key in seen:
                raise PolicyError(f"rule {self.rule_id!r}: duplicate match key {key!r}")
            seen.add(key)


@dataclass(frozen=True)
class TraceEntry:
    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    allowed: bool
    effect: str
    rule_id: str | None
    trace: tuple[TraceEntry, ...]
    explanation: str


def _same(a: Any, b: Any) -> bool:
    # bool is an int subclass; keep True != 1.
    return type(a) is type(b) and a == b


def parse_rules(records: Iterable[Mapping[str, Any]]) -> tuple[Rule, ...]:
    """Build rules from dict records ``{"id", "effect", "match"}``, preserving order."""
    if isinstance(records, (str, bytes, Mapping)) or not hasattr(records, "__iter__"):
        raise PolicyError("records must be an iterable of mappings")
    rules: list[Rule] = []
    ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise PolicyError(f"record {index} must be a mapping")
        keys = set(record)
        unknown = sorted(str(k) for k in keys - _RECORD_KEYS)
        if unknown:
            raise PolicyError(f"record {index} has unknown keys: {', '.join(unknown)}")
        for required in ("id", "effect"):
            if required not in record:
                raise PolicyError(f"record {index} is missing {required!r}")
        match = record.get("match", {})
        if not isinstance(match, Mapping):
            raise PolicyError(f"record {index}: match must be a mapping")
        for key in match:
            if not isinstance(key, str):
                raise PolicyError(f"record {index}: match keys must be strings")
        rule = Rule(record["id"], record["effect"], tuple(sorted(match.items())))
        if rule.rule_id in ids:
            raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
        ids.add(rule.rule_id)
        rules.append(rule)
    return tuple(rules)


def evaluate(rules: Iterable[Rule], attributes: Mapping[str, Any]) -> Decision:
    """Evaluate rules in order; the first matching rule decides, else default deny."""
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        _check_name(key, "attribute key")
        _check_scalar(value, f"attribute {key!r}")
    if isinstance(rules, (str, bytes, Mapping)) or not hasattr(rules, "__iter__"):
        raise PolicyError("rules must be an iterable of Rule")
    rule_list = list(rules)
    ids: set[str] = set()
    for rule in rule_list:
        if not isinstance(rule, Rule):
            raise PolicyError("rules must contain only Rule instances")
        if rule.rule_id in ids:
            raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
        ids.add(rule.rule_id)

    trace: list[TraceEntry] = []
    for rule in rule_list:
        reason = ""
        for key, expected in rule.match:
            if key not in attributes:
                reason = f"attribute {key!r} is missing"
            elif not _same(attributes[key], expected):
                reason = f"attribute {key!r} is {attributes[key]!r}, expected {expected!r}"
            if reason:
                break
        if reason:
            trace.append(TraceEntry(rule.rule_id, False, reason))
            continue
        reason = "all conditions matched" if rule.match else "catch-all rule"
        trace.append(TraceEntry(rule.rule_id, True, reason))
        return Decision(
            rule.effect == ALLOW,
            rule.effect,
            rule.rule_id,
            tuple(trace),
            f"{rule.effect} by rule {rule.rule_id!r}: {reason}",
        )
    return Decision(
        DEFAULT_EFFECT == ALLOW,
        DEFAULT_EFFECT,
        None,
        tuple(trace),
        f"{DEFAULT_EFFECT} by default: no rule matched",
    )

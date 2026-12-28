"""Evaluate ordered allow/deny rule tables against resource attributes.

A :class:`PolicyTable` is an ordered sequence of :class:`Rule` objects plus a
default effect.  Each rule holds zero or more :class:`Condition` objects that
must *all* hold for the rule to match; a rule without conditions matches every
resource.  :func:`evaluate` walks the rules in order and stops at the first
match, returning a :class:`Decision` whose ``trace`` explains, rule by rule,
why each one was skipped and which one decided the outcome.  When no rule
matches the table's ``default_effect`` applies.

Resource attributes are a mapping of non-empty string keys to scalar values
(``str``, ``int``, ``float`` or ``bool``).  :func:`parse_table` builds a table
from plain records (for example decoded JSON) with strict validation; every
problem raises :class:`PolicyEvalError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

ALLOW = "allow"
DENY = "deny"
EFFECTS = frozenset({ALLOW, DENY})

OPERATORS = frozenset(
    {"eq", "ne", "in", "not_in", "exists", "missing", "prefix", "lt", "le", "gt", "ge"}
)
_SET_OPERATORS = frozenset({"in", "not_in"})
_PRESENCE_OPERATORS = frozenset({"exists", "missing"})
_ORDER_OPERATORS = frozenset({"lt", "le", "gt", "ge"})

Scalar = Union[str, int, float, bool]


class PolicyEvalError(ValueError):
    """Raised for malformed rules, tables, records or attributes."""


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float, bool))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyEvalError(f"{what} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute.

    ``value`` is a scalar for comparison operators, a non-empty tuple of
    scalars for ``in``/``not_in`` and ``None`` for ``exists``/``missing``.
    ``prefix`` needs a string value and ``lt``/``le``/``gt``/``ge`` a number.
    """

    attribute: str
    operator: str
    value: Scalar | tuple[Scalar, ...] | None = None

    def __post_init__(self) -> None:
        _require_name(self.attribute, "condition attribute")
        if self.operator not in OPERATORS:
            raise PolicyEvalError(
                f"unknown operator {self.operator!r}; expected one of {sorted(OPERATORS)}"
            )
        op, value = self.operator, self.value
        if op in _PRESENCE_OPERATORS:
            if value is not None:
                raise PolicyEvalError(f"operator {op!r} takes no value")
        elif op in _SET_OPERATORS:
            if isinstance(value, list):
                value = tuple(value)
                object.__setattr__(self, "value", value)
            if not isinstance(value, tuple) or not value:
                raise PolicyEvalError(f"operator {op!r} needs a non-empty list of values")
            if not all(_is_scalar(item) for item in value):
                raise PolicyEvalError(f"operator {op!r} values must be scalars")
        elif op == "prefix":
            if not isinstance(value, str):
                raise PolicyEvalError("operator 'prefix' needs a string value")
        elif op in _ORDER_OPERATORS:
            if not _is_number(value):
                raise PolicyEvalError(f"operator {op!r} needs a numeric value")
        elif not _is_scalar(value):
            raise PolicyEvalError(f"operator {op!r} needs a scalar value")

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return whether the condition holds and a human-readable reason."""
        name, op, expected = self.attribute, self.operator, self.value
        present = name in attributes
        if op == "exists":
            return present, f"{name} {'is present' if present else 'is missing'}"
        if op == "missing":
            return not present, f"{name} {'is present' if present else 'is missing'}"
        if not present:
            return False, f"{name} is missing"
        actual = attributes[name]
        if op == "eq":
            ok = _same(actual, expected)
        elif op == "ne":
            ok = not _same(actual, expected)
        elif op in _SET_OPERATORS:
            member = any(_same(actual, item) for item in expected)  # type: ignore[union-attr]
            ok = member if op == "in" else not member
        elif op == "prefix":
            ok = isinstance(actual, str) and actual.startswith(expected)  # type: ignore[arg-type]
        else:
            ok = _is_number(actual) and _compare(op, actual, expected)  # type: ignore[arg-type]
        return ok, f"{name}={actual!r} {op} {expected!r} is {str(ok).lower()}"


def _same(left: Scalar, right: object) -> bool:
    # Keep bool distinct from int so True never equals 1.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def _compare(op: str, actual: float, expected: float) -> bool:
    if op == "lt":
        return actual < expected
    if op == "le":
        return actual <= expected
    if op == "gt":
        return actual > expected
    return actual >= expected


@dataclass(frozen=True)
class Rule:
    """An ordered table entry: ``effect`` applies when every condition holds."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _require_name(self.rule_id, "rule_id")
        if self.effect not in EFFECTS:
            raise PolicyEvalError(
                f"rule {self.rule_id!r}: effect must be 'allow' or 'deny', got {self.effect!r}"
            )
        if isinstance(self.conditions, list):
            object.__setattr__(self, "conditions", tuple(self.conditions))
        if not isinstance(self.conditions, tuple) or not all(
            isinstance(item, Condition) for item in self.conditions
        ):
            raise PolicyEvalError(f"rule {self.rule_id!r}: conditions must be Condition objects")


@dataclass(frozen=True)
class PolicyTable:
    """Ordered rules evaluated first-match-wins, with a fallback effect."""

    rules: tuple[Rule, ...] = ()
    default_effect: str = DENY

    def __post_init__(self) -> None:
        if isinstance(self.rules, list):
            object.__setattr__(self, "rules", tuple(self.rules))
        if not isinstance(self.rules, tuple) or not all(
            isinstance(rule, Rule) for rule in self.rules
        ):
            raise PolicyEvalError("rules must be Rule objects")
        if self.default_effect not in EFFECTS:
            raise PolicyEvalError(
                f"default_effect must be 'allow' or 'deny', got {self.default_effect!r}"
            )
        seen: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen:
                raise PolicyEvalError(f"duplicate rule_id {rule.rule_id!r}")
            seen.add(rule.rule_id)


@dataclass(frozen=True)
class TraceStep:
    """Why one rule did or did not match, in evaluation order."""

    rule_id: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`evaluate`.

    ``matched_rule`` is ``None`` when the default effect applied.  ``trace``
    lists every rule examined, ending with the matching one if any.
    """

    effect: str
    matched_rule: str | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == ALLOW

    def explain(self) -> str:
        """Render the trace and outcome as deterministic multi-line text."""
        lines = [
            f"{step.rule_id}: {'match' if step.matched else 'skip'} ({step.reason})"
            for step in self.trace
        ]
        source = f"rule {self.matched_rule}" if self.matched_rule else "default"
        lines.append(f"decision: {self.effect} by {source}")
        return "\n".join(lines)


def validate_attributes(attributes: object) -> dict[str, Scalar]:
    """Return a key-sorted copy of ``attributes`` or raise on malformed input."""
    if not isinstance(attributes, Mapping):
        raise PolicyEvalError("attributes must be a mapping")
    for key, value in attributes.items():
        _require_name(key, "attribute name")
        if not _is_scalar(value):
            raise PolicyEvalError(f"attribute {key!r} must be a scalar, got {type(value).__name__}")
    return {key: attributes[key] for key in sorted(attributes)}


def evaluate(table: PolicyTable, attributes: Mapping[str, Scalar]) -> Decision:
    """Evaluate ``table`` against ``attributes``; the first matching rule wins."""
    if not isinstance(table, PolicyTable):
        raise PolicyEvalError("table must be a PolicyTable")
    attrs = validate_attributes(attributes)
    trace: list[TraceStep] = []
    for rule in table.rules:
        matched, reason = _match_rule(rule, attrs)
        trace.append(TraceStep(rule.rule_id, matched, reason))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(table.default_effect, None, tuple(trace))


def evaluate_many(
    table: PolicyTable, resources: Iterable[Mapping[str, Scalar]]
) -> tuple[Decision, ...]:
    """Evaluate each resource in input order."""
    return tuple(evaluate(table, resource) for resource in resources)


def _match_rule(rule: Rule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    if not rule.conditions:
        return True, "no conditions"
    reasons: list[str] = []
    for condition in rule.conditions:
        ok, reason = condition.check(attributes)
        if not ok:
            return False, reason
        reasons.append(reason)
    return True, "; ".join(reasons)


def parse_condition(record: object) -> Condition:
    """Build a :class:`Condition` from ``{"attribute", "operator", "value"?}``."""
    if not isinstance(record, Mapping):
        raise PolicyEvalError("condition record must be a mapping")
    _reject_unknown(record, {"attribute", "operator", "value"}, "condition")
    for key in ("attribute", "operator"):
        if key not in record:
            raise PolicyEvalError(f"condition record missing {key!r}")
    return Condition(record["attribute"], record["operator"], record.get("value"))


def parse_rule(record: object) -> Rule:
    """Build a :class:`Rule` from ``{"id", "effect", "when"?}``."""
    if not isinstance(record, Mapping):
        raise PolicyEvalError("rule record must be a mapping")
    _reject_unknown(record, {"id", "effect", "when"}, "rule")
    for key in ("id", "effect"):
        if key not in record:
            raise PolicyEvalError(f"rule record missing {key!r}")
    when = record.get("when", [])
    if not isinstance(when, list):
        raise PolicyEvalError(f"rule {record['id']!r}: 'when' must be a list")
    return Rule(record["id"], record["effect"], tuple(parse_condition(item) for item in when))


def parse_table(record: object) -> PolicyTable:
    """Build a :class:`PolicyTable` from ``{"rules", "default"?}``."""
    if not isinstance(record, Mapping):
        raise PolicyEvalError("table record must be a mapping")
    _reject_unknown(record, {"rules", "default"}, "table")
    rules = record.get("rules", [])
    if not isinstance(rules, list):
        raise PolicyEvalError("'rules' must be a list")
    return PolicyTable(tuple(parse_rule(item) for item in rules), record.get("default", DENY))


def _reject_unknown(record: Mapping[Any, Any], allowed: set[str], what: str) -> None:
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise PolicyEvalError(f"{what} record has unknown keys: {unknown}")

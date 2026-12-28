"""Evaluate ordered allow/deny rule tables against resource attributes.

A :class:`PolicyTable` is an ordered tuple of :class:`Rule` objects plus a
default effect.  :func:`evaluate` walks the rules in order and the first rule
whose conditions all hold decides the outcome; later rules are never
consulted.  The returned :class:`Decision` carries a trace with one
:class:`TraceStep` per rule examined, explaining why each rule did or did not
match, so callers can show exactly how a decision was reached.

A rule with no conditions matches every resource, which makes it a natural
catch-all at the end of a table.  Conditions compare a single attribute with
one of the operators in :data:`OPERATORS`; a condition on a missing attribute
never matches (except ``missing``), and ordering operators only accept
numbers.  :func:`parse_table` builds a table from plain mappings (for example
decoded JSON) and rejects malformed records with :class:`PolicyError`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ALLOW = "allow"
DENY = "deny"
EFFECTS = (ALLOW, DENY)

Scalar = str | int | float | bool

_VALUE_OPERATORS = ("eq", "ne", "prefix", "lt", "le", "gt", "ge")
_SET_OPERATORS = ("in", "not_in")
_PRESENCE_OPERATORS = ("exists", "missing")
_ORDERING_OPERATORS = ("lt", "le", "gt", "ge")
OPERATORS = _VALUE_OPERATORS + _SET_OPERATORS + _PRESENCE_OPERATORS

_RULE_KEYS = frozenset({"id", "effect", "conditions"})
_CONDITION_KEYS = frozenset({"attribute", "operator", "value"})


class PolicyError(ValueError):
    """Raised for malformed rules, tables or attributes."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float, bool))


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{what} must be a non-empty string")
    if value != value.strip():
        raise PolicyError(f"{what} must not have surrounding whitespace: {value!r}")
    return value


def _require_effect(value: object) -> str:
    if value not in EFFECTS:
        raise PolicyError(f"effect must be one of {EFFECTS}, got {value!r}")
    return value  # type: ignore[return-value]


@dataclass(frozen=True)
class Condition:
    """A test of one resource attribute.

    ``value`` must be a scalar for ``eq``/``ne``/``prefix`` and the ordering
    operators (a number for ``lt``/``le``/``gt``/``ge``, a string for
    ``prefix``), a non-empty tuple of scalars for ``in``/``not_in``, and
    ``None`` for ``exists``/``missing``.
    """

    attribute: str
    operator: str
    value: Scalar | tuple[Scalar, ...] | None = None

    def __post_init__(self) -> None:
        _require_name(self.attribute, "condition attribute")
        if self.operator not in OPERATORS:
            raise PolicyError(
                f"unknown operator {self.operator!r}; expected one of {OPERATORS}"
            )
        if self.operator in _PRESENCE_OPERATORS:
            if self.value is not None:
                raise PolicyError(f"operator {self.operator!r} takes no value")
        elif self.operator in _SET_OPERATORS:
            if isinstance(self.value, list):
                object.__setattr__(self, "value", tuple(self.value))
            if not isinstance(self.value, tuple) or not self.value:
                raise PolicyError(
                    f"operator {self.operator!r} needs a non-empty tuple of values"
                )
            if not all(_is_scalar(item) for item in self.value):
                raise PolicyError(f"operator {self.operator!r} values must be scalars")
        elif self.operator in _ORDERING_OPERATORS:
            if not _is_number(self.value):
                raise PolicyError(f"operator {self.operator!r} needs a numeric value")
        elif self.operator == "prefix":
            if not isinstance(self.value, str):
                raise PolicyError("operator 'prefix' needs a string value")
        elif not _is_scalar(self.value):
            raise PolicyError(f"operator {self.operator!r} needs a scalar value")

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return whether the condition holds and a short explanation."""
        present = self.attribute in attributes
        if self.operator == "exists":
            return present, f"{self.attribute} {'is' if present else 'is not'} present"
        if self.operator == "missing":
            return not present, f"{self.attribute} {'is' if present else 'is not'} present"
        if not present:
            return False, f"{self.attribute} is not present"

        actual = attributes[self.attribute]
        expected = self.value
        if self.operator in _ORDERING_OPERATORS and not _is_number(actual):
            return False, f"{self.attribute}={actual!r} is not a number"
        if self.operator == "prefix" and not isinstance(actual, str):
            return False, f"{self.attribute}={actual!r} is not a string"

        holds = _apply(self.operator, actual, expected)
        verdict = "holds" if holds else "fails"
        return holds, f"{self.attribute}={actual!r} {self.operator} {expected!r} {verdict}"


def _same(left: Scalar, right: Scalar) -> bool:
    """Equality that keeps booleans distinct from the numbers 0 and 1."""
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _apply(operator: str, actual: Scalar, expected: object) -> bool:
    if operator == "eq":
        return _same(actual, expected)  # type: ignore[arg-type]
    if operator == "ne":
        return not _same(actual, expected)  # type: ignore[arg-type]
    if operator == "in":
        return any(_same(actual, item) for item in expected)  # type: ignore[union-attr]
    if operator == "not_in":
        return not any(_same(actual, item) for item in expected)  # type: ignore[union-attr]
    if operator == "prefix":
        return actual.startswith(expected)  # type: ignore[union-attr, arg-type]
    if operator == "lt":
        return actual < expected  # type: ignore[operator]
    if operator == "le":
        return actual <= expected  # type: ignore[operator]
    if operator == "gt":
        return actual > expected  # type: ignore[operator]
    return actual >= expected  # type: ignore[operator]


@dataclass(frozen=True)
class Rule:
    """An allow or deny rule that matches when all its conditions hold."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _require_name(self.rule_id, "rule_id")
        _require_effect(self.effect)
        if isinstance(self.conditions, list):
            object.__setattr__(self, "conditions", tuple(self.conditions))
        if not isinstance(self.conditions, tuple) or not all(
            isinstance(condition, Condition) for condition in self.conditions
        ):
            raise PolicyError(f"rule {self.rule_id!r} conditions must be Condition objects")


@dataclass(frozen=True)
class PolicyTable:
    """Ordered rules plus the effect used when no rule matches."""

    rules: tuple[Rule, ...] = ()
    default_effect: str = DENY

    def __post_init__(self) -> None:
        if isinstance(self.rules, list):
            object.__setattr__(self, "rules", tuple(self.rules))
        if not isinstance(self.rules, tuple) or not all(
            isinstance(rule, Rule) for rule in self.rules
        ):
            raise PolicyError("rules must be Rule objects")
        seen: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen:
                raise PolicyError(f"duplicate rule_id {rule.rule_id!r}")
            seen.add(rule.rule_id)
        _require_effect(self.default_effect)


@dataclass(frozen=True)
class TraceStep:
    """Why one rule did or did not match during evaluation."""

    index: int
    rule_id: str
    effect: str
    matched: bool
    reason: str

    def describe(self) -> str:
        outcome = "matched" if self.matched else "skipped"
        return f"#{self.index} {self.rule_id} ({self.effect}) {outcome}: {self.reason}"


@dataclass(frozen=True)
class Decision:
    """The outcome of :func:`evaluate` with its first-match trace."""

    effect: str
    matched_rule_id: str | None
    trace: tuple[TraceStep, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == ALLOW

    def explain(self) -> str:
        """Render the trace and final outcome as deterministic text lines."""
        lines = [step.describe() for step in self.trace]
        if self.matched_rule_id is None:
            lines.append(f"no rule matched; default {self.effect}")
        else:
            lines.append(f"decision {self.effect} by rule {self.matched_rule_id}")
        return "\n".join(lines)


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        _require_name(key, "attribute name")
        if not _is_scalar(value):
            raise PolicyError(f"attribute {key!r} must be a scalar, got {type(value).__name__}")
    return attributes


def _match_rule(rule: Rule, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
    if not rule.conditions:
        return True, "no conditions"
    reasons = []
    for condition in rule.conditions:
        holds, reason = condition.check(attributes)
        if not holds:
            return False, reason
        reasons.append(reason)
    return True, "; ".join(reasons)


def evaluate(table: PolicyTable, attributes: Mapping[str, Scalar]) -> Decision:
    """Evaluate ``table`` against ``attributes``; the first matching rule wins."""
    if not isinstance(table, PolicyTable):
        raise PolicyError("table must be a PolicyTable")
    attributes = _validate_attributes(attributes)
    trace: list[TraceStep] = []
    for index, rule in enumerate(table.rules):
        matched, reason = _match_rule(rule, attributes)
        trace.append(TraceStep(index, rule.rule_id, rule.effect, matched, reason))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(table.default_effect, None, tuple(trace))


def _parse_condition(record: object, where: str) -> Condition:
    if not isinstance(record, Mapping):
        raise PolicyError(f"{where}: condition must be a mapping")
    unknown = sorted(set(record) - _CONDITION_KEYS)
    if unknown:
        raise PolicyError(f"{where}: unknown condition keys {unknown}")
    for key in ("attribute", "operator"):
        if key not in record:
            raise PolicyError(f"{where}: condition is missing {key!r}")
    try:
        return Condition(record["attribute"], record["operator"], record.get("value"))
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None


def _parse_rule(record: object, index: int) -> Rule:
    where = f"rule[{index}]"
    if not isinstance(record, Mapping):
        raise PolicyError(f"{where}: rule must be a mapping")
    unknown = sorted(set(record) - _RULE_KEYS)
    if unknown:
        raise PolicyError(f"{where}: unknown rule keys {unknown}")
    for key in ("id", "effect"):
        if key not in record:
            raise PolicyError(f"{where}: rule is missing {key!r}")
    raw_conditions = record.get("conditions", ())
    if isinstance(raw_conditions, (str, bytes)) or not isinstance(raw_conditions, Sequence):
        raise PolicyError(f"{where}: conditions must be a list")
    conditions = tuple(
        _parse_condition(item, f"{where}.conditions[{position}]")
        for position, item in enumerate(raw_conditions)
    )
    try:
        return Rule(record["id"], record["effect"], conditions)
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None


def parse_table(records: Sequence[Mapping[str, object]], default_effect: str = DENY) -> PolicyTable:
    """Build a :class:`PolicyTable` from plain rule mappings, in order.

    Each record has an ``id``, an ``effect`` and an optional ``conditions``
    list of ``{"attribute", "operator", "value"}`` mappings.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise PolicyError("records must be a list of rule mappings")
    rules = tuple(_parse_rule(record, index) for index, record in enumerate(records))
    return PolicyTable(rules, default_effect)

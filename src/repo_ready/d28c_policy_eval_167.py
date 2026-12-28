"""Evaluate ordered allow/deny rule tables against resource attributes.

A rule table is an ordered sequence of :class:`Rule` objects.  Each rule has
an ``effect`` (``"allow"`` or ``"deny"``) and a tuple of :class:`Condition`
objects that must *all* hold for the rule to match; a rule without conditions
matches every resource.  :func:`evaluate` walks the table in order and stops at
the first matching rule.  When nothing matches, the caller-supplied default
effect applies.

The returned :class:`Decision` carries a trace with one :class:`RuleTrace` per
rule that was examined, in table order, explaining why each rule did or did
not match.  :func:`render_trace` turns a decision into stable plain text.

Raw records (for example loaded from JSON) are converted with
:func:`parse_rules`; malformed records raise :class:`PolicyError`, a
``ValueError`` subclass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

Scalar = Union[str, int, float, bool]

EFFECTS = ("allow", "deny")
EQUALITY_OPS = ("eq", "ne")
MEMBERSHIP_OPS = ("in", "not_in")
PRESENCE_OPS = ("exists", "missing")
ORDERING_OPS = ("lt", "le", "gt", "ge")
OPERATORS = EQUALITY_OPS + MEMBERSHIP_OPS + PRESENCE_OPS + ORDERING_OPS

_ORDERING_SYMBOLS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_RULE_KEYS = frozenset({"id", "effect", "when"})
_CONDITION_KEYS = frozenset({"attribute", "op", "value"})


class PolicyError(ValueError):
    """Raised for malformed rules, conditions, or attributes."""


def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float, bool))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{what} must be a non-empty string")
    return value.strip()


def _same(left: Scalar, right: Scalar) -> bool:
    # Python treats True == 1; policy values keep booleans distinct from numbers.
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    return left == right


@dataclass(frozen=True)
class Condition:
    """A single test of one resource attribute.

    ``value`` is a scalar for ``eq``/``ne``, a non-empty tuple of scalars for
    ``in``/``not_in``, a number for ``lt``/``le``/``gt``/``ge`` and ``None``
    for ``exists``/``missing``.  Lists given for membership are frozen to
    tuples.
    """

    attribute: str
    op: str
    value: Scalar | tuple[Scalar, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "attribute", _require_name(self.attribute, "condition attribute"))
        if self.op not in OPERATORS:
            raise PolicyError(f"unknown operator {self.op!r}; expected one of {', '.join(OPERATORS)}")
        if self.op in PRESENCE_OPS:
            if self.value is not None:
                raise PolicyError(f"operator {self.op!r} takes no value")
        elif self.op in MEMBERSHIP_OPS:
            if not isinstance(self.value, (list, tuple)) or not self.value:
                raise PolicyError(f"operator {self.op!r} requires a non-empty list of values")
            if not all(_is_scalar(item) for item in self.value):
                raise PolicyError(f"operator {self.op!r} values must be str, int, float or bool")
            object.__setattr__(self, "value", tuple(self.value))
        elif self.op in ORDERING_OPS:
            if not _is_number(self.value):
                raise PolicyError(f"operator {self.op!r} requires a numeric value")
        elif not _is_scalar(self.value):
            raise PolicyError(f"operator {self.op!r} requires a str, int, float or bool value")

    def describe(self) -> str:
        """Return a compact, stable description such as ``env eq 'prod'``."""
        if self.op in PRESENCE_OPS:
            return f"{self.attribute} {self.op}"
        if self.op in ORDERING_OPS:
            return f"{self.attribute} {_ORDERING_SYMBOLS[self.op]} {self.value!r}"
        return f"{self.attribute} {self.op} {self.value!r}"

    def check(self, attributes: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Test ``attributes`` and return ``(matched, reason)``."""
        present = self.attribute in attributes
        if self.op == "exists":
            return present, f"{self.attribute} is {'present' if present else 'missing'}"
        if self.op == "missing":
            return not present, f"{self.attribute} is {'present' if present else 'missing'}"
        if not present:
            return False, f"{self.attribute} is missing"
        actual = attributes[self.attribute]
        if self.op in ORDERING_OPS:
            if not _is_number(actual):
                return False, f"{self.attribute}={actual!r} is not numeric"
            matched = _compare(self.op, actual, self.value)  # type: ignore[arg-type]
        elif self.op in MEMBERSHIP_OPS:
            found = any(_same(actual, item) for item in self.value)  # type: ignore[union-attr]
            matched = found if self.op == "in" else not found
        else:
            equal = _same(actual, self.value)  # type: ignore[arg-type]
            matched = equal if self.op == "eq" else not equal
        verdict = "satisfies" if matched else "fails"
        return matched, f"{self.attribute}={actual!r} {verdict} {self.describe()}"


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
        object.__setattr__(self, "rule_id", _require_name(self.rule_id, "rule id"))
        if self.effect not in EFFECTS:
            raise PolicyError(f"rule {self.rule_id!r}: effect must be 'allow' or 'deny', got {self.effect!r}")
        if not isinstance(self.conditions, (list, tuple)):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be a sequence")
        if not all(isinstance(condition, Condition) for condition in self.conditions):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be Condition instances")
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class RuleTrace:
    """Why one examined rule did or did not match."""

    rule_id: str
    effect: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class Decision:
    """The outcome of :func:`evaluate`.

    ``rule_id`` is the first matching rule, or ``None`` when the default
    effect applied.  ``trace`` lists every examined rule in table order.
    """

    effect: str
    rule_id: str | None
    trace: tuple[RuleTrace, ...]

    @property
    def allowed(self) -> bool:
        return self.effect == "allow"

    @property
    def is_default(self) -> bool:
        return self.rule_id is None


def _parse_condition(record: object, rule_id: str, index: int) -> Condition:
    where = f"rule {rule_id!r} condition {index}"
    if not isinstance(record, Mapping):
        raise PolicyError(f"{where}: must be a mapping")
    unknown = sorted(str(key) for key in set(record) - _CONDITION_KEYS)
    if unknown:
        raise PolicyError(f"{where}: unknown keys {', '.join(unknown)}")
    if "attribute" not in record or "op" not in record:
        raise PolicyError(f"{where}: requires 'attribute' and 'op'")
    try:
        return Condition(record["attribute"], record["op"], record.get("value"))
    except PolicyError as exc:
        raise PolicyError(f"{where}: {exc}") from None


def parse_rules(records: Iterable[Mapping[str, object]]) -> tuple[Rule, ...]:
    """Build an ordered rule table from raw mappings.

    Each record has ``id`` and ``effect`` keys and an optional ``when`` list of
    condition mappings (``attribute``, ``op``, optional ``value``).  Unknown
    keys, duplicate ids, and invalid values raise :class:`PolicyError`.
    Table order is preserved exactly.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise PolicyError("records must be an iterable of mappings")
    rules: list[Rule] = []
    seen: set[str] = set()
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise PolicyError(f"rule {position}: must be a mapping")
        unknown = sorted(str(key) for key in set(record) - _RULE_KEYS)
        if unknown:
            raise PolicyError(f"rule {position}: unknown keys {', '.join(unknown)}")
        rule_id = _require_name(record.get("id"), f"rule {position} id")
        if rule_id in seen:
            raise PolicyError(f"duplicate rule id {rule_id!r}")
        seen.add(rule_id)
        when = record.get("when", ())
        if not isinstance(when, (list, tuple)):
            raise PolicyError(f"rule {rule_id!r}: 'when' must be a list of conditions")
        conditions = tuple(_parse_condition(item, rule_id, index) for index, item in enumerate(when))
        rules.append(Rule(rule_id, record.get("effect"), conditions))  # type: ignore[arg-type]
    return tuple(rules)


def _validate_attributes(attributes: object) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        if not isinstance(key, str) or not key.strip():
            raise PolicyError("attribute names must be non-empty strings")
        if not _is_scalar(value):
            raise PolicyError(f"attribute {key!r} must be str, int, float or bool")
    return attributes


def _check_rule(rule: Rule, attributes: Mapping[str, Scalar]) -> RuleTrace:
    if not rule.conditions:
        return RuleTrace(rule.rule_id, rule.effect, True, "no conditions (matches everything)")
    reasons: list[str] = []
    for condition in rule.conditions:
        matched, reason = condition.check(attributes)
        if not matched:
            return RuleTrace(rule.rule_id, rule.effect, False, reason)
        reasons.append(reason)
    return RuleTrace(rule.rule_id, rule.effect, True, "; ".join(reasons))


def evaluate(
    rules: Iterable[Rule],
    attributes: Mapping[str, Scalar],
    *,
    default_effect: str = "deny",
) -> Decision:
    """Return the effect of the first rule in ``rules`` matching ``attributes``.

    Rules are examined in order and evaluation stops at the first match.
    Duplicate rule ids are rejected so that traces stay unambiguous.
    """
    if default_effect not in EFFECTS:
        raise PolicyError(f"default_effect must be 'allow' or 'deny', got {default_effect!r}")
    checked = _validate_attributes(attributes)
    table = tuple(rules)
    if not all(isinstance(rule, Rule) for rule in table):
        raise PolicyError("rules must be Rule instances")
    ids = [rule.rule_id for rule in table]
    if len(set(ids)) != len(ids):
        raise PolicyError("rule ids must be unique")
    trace: list[RuleTrace] = []
    for rule in table:
        entry = _check_rule(rule, checked)
        trace.append(entry)
        if entry.matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default_effect, None, tuple(trace))


def render_trace(decision: Decision) -> str:
    """Render ``decision`` as deterministic plain text, one line per rule."""
    if decision.rule_id is None:
        header = f"{decision.effect.upper()} (default: no rule matched)"
    else:
        header = f"{decision.effect.upper()} by rule {decision.rule_id}"
    lines = [header]
    for entry in decision.trace:
        mark = "match" if entry.matched else "skip"
        lines.append(f"  [{mark}] {entry.rule_id} ({entry.effect}): {entry.reason}")
    return "\n".join(lines) + "\n"

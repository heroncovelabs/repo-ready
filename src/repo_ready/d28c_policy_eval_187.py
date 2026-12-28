"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-187).  A policy is an ordered tuple of
:class:`Rule` objects.  Each rule has a unique ``name``, an ``effect`` of
``"allow"`` or ``"deny"``, and a tuple of :class:`Condition` objects that must
all hold (logical AND).  A rule without conditions matches every resource.

:func:`evaluate_policy` walks the rules in order and stops at the first rule
that matches.  The returned :class:`PolicyDecision` carries that rule's effect
and a :class:`TraceStep` for every rule examined, which explains why earlier
rules did not match.  When no rule matches, ``default_effect`` applies and the
trace covers every rule.

Condition operators:

- ``eq`` / ``ne``: attribute equals / differs from a scalar value.
- ``in`` / ``not_in``: attribute is / is not one of a non-empty tuple of scalars.
- ``exists`` / ``absent``: attribute is present / missing (no value).

A missing attribute makes every operator except ``absent`` false.  Scalars are
``str``, ``bool``, ``int`` and finite ``float``.  A value only compares equal
to a value of the same kind (text, boolean or number), so a mismatched kind
is a non-match, not an error.

:func:`parse_rules` builds rules from plain mappings, such as parsed JSON or
YAML, with the same validation.  Every public function raises
:class:`PolicyError` (a ``ValueError``) on invalid input.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "ALLOWED_EFFECTS",
    "OPERATORS",
    "Condition",
    "PolicyDecision",
    "PolicyError",
    "Rule",
    "Scalar",
    "TraceStep",
    "evaluate_policy",
    "parse_rules",
]

Scalar = Union[str, bool, int, float]

ALLOWED_EFFECTS: tuple[str, ...] = ("allow", "deny")
OPERATORS: tuple[str, ...] = ("eq", "ne", "in", "not_in", "exists", "absent")

_VALUELESS_OPERATORS = frozenset({"exists", "absent"})
_SET_OPERATORS = frozenset({"in", "not_in"})
_SCALAR_OPERATORS = frozenset({"eq", "ne"})


class PolicyError(ValueError):
    """Raised when a rule, condition, attribute or argument is invalid."""


@dataclass(frozen=True)
class Condition:
    """One test on a single resource attribute.

    ``value`` is a scalar for ``eq``/``ne``, a non-empty tuple of scalars for
    ``in``/``not_in`` and ``None`` for ``exists``/``absent``.
    """

    attribute: str
    op: str
    value: Any = None

    def __post_init__(self) -> None:
        _check_name(self.attribute, "condition attribute")
        if not isinstance(self.op, str) or self.op not in OPERATORS:
            raise PolicyError(f"unknown operator {self.op!r}; expected one of {OPERATORS}")
        if self.op in _VALUELESS_OPERATORS:
            if self.value is not None:
                raise PolicyError(f"operator {self.op!r} takes no value")
        elif self.op in _SCALAR_OPERATORS:
            _check_scalar(self.value, f"value for {self.op!r}")
        else:
            if not isinstance(self.value, tuple):
                raise PolicyError(f"operator {self.op!r} needs a tuple of values")
            if not self.value:
                raise PolicyError(f"operator {self.op!r} needs at least one value")
            for item in self.value:
                _check_scalar(item, f"element of value for {self.op!r}")

    def describe(self) -> str:
        if self.op in _VALUELESS_OPERATORS:
            return f"{self.attribute} {self.op}"
        if self.op in _SET_OPERATORS:
            return f"{self.attribute} {self.op} {list(self.value)!r}"
        return f"{self.attribute} {self.op} {self.value!r}"


@dataclass(frozen=True)
class Rule:
    """A named allow or deny rule; all ``when`` conditions must hold."""

    name: str
    effect: str
    when: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.name, "rule name")
        if not isinstance(self.effect, str) or self.effect not in ALLOWED_EFFECTS:
            raise PolicyError(
                f"rule {self.name!r}: effect must be one of {ALLOWED_EFFECTS}, got {self.effect!r}"
            )
        if not isinstance(self.when, tuple):
            raise PolicyError(f"rule {self.name!r}: when must be a tuple of Condition")
        for cond in self.when:
            if not isinstance(cond, Condition):
                raise PolicyError(f"rule {self.name!r}: when must contain Condition objects")


@dataclass(frozen=True)
class TraceStep:
    """Outcome of examining one rule during evaluation."""

    index: int
    rule: str
    effect: str
    matched: bool
    reason: str


@dataclass(frozen=True)
class PolicyDecision:
    """Result of :func:`evaluate_policy`.

    ``rule`` is the name of the first matching rule, or ``None`` when the
    default effect applied.  ``trace`` lists the examined rules in order.
    """

    effect: str
    rule: str | None
    used_default: bool
    trace: tuple[TraceStep, ...]

    def explain(self) -> str:
        """Return a short human-readable explanation of the decision."""
        if self.used_default:
            return f"no rule matched; default {self.effect}"
        return f"first match: rule {self.rule!r} -> {self.effect}"


def evaluate_policy(
    rules: Sequence[Rule],
    attributes: Mapping[str, Scalar],
    *,
    default_effect: str = "deny",
) -> PolicyDecision:
    """Return the decision of the first rule in ``rules`` matching ``attributes``.

    ``rules`` must be a list or tuple of :class:`Rule`; rule names must be
    unique.  ``attributes`` maps non-empty attribute names to scalars.
    ``default_effect`` is ``"allow"`` or ``"deny"`` and applies when nothing
    matches.
    """
    if not isinstance(rules, (list, tuple)):
        raise PolicyError("rules must be a list or tuple of Rule")
    if not isinstance(default_effect, str) or default_effect not in ALLOWED_EFFECTS:
        raise PolicyError(f"default_effect must be one of {ALLOWED_EFFECTS}")
    attrs = _check_attributes(attributes)

    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Rule):
            raise PolicyError("rules must contain only Rule objects")
        if rule.name in seen:
            raise PolicyError(f"duplicate rule name {rule.name!r}")
        seen.add(rule.name)

    trace: list[TraceStep] = []
    for index, rule in enumerate(rules):
        matched, reason = _match_rule(rule, attrs)
        trace.append(TraceStep(index, rule.name, rule.effect, matched, reason))
        if matched:
            return PolicyDecision(rule.effect, rule.name, False, tuple(trace))
    return PolicyDecision(default_effect, None, True, tuple(trace))


def parse_rules(records: Sequence[Mapping[str, Any]]) -> tuple[Rule, ...]:
    """Build :class:`Rule` objects from plain mappings, keeping their order.

    Each record needs ``name`` and ``effect``.  ``when`` is optional (absent
    or ``None`` means no conditions) and otherwise a list of mappings with
    ``attribute``, ``op`` and, unless the operator takes none, ``value``.
    Lists of values for ``in``/``not_in`` become tuples.  Unknown keys are
    rejected so that typos do not silently change a policy.
    """
    if not isinstance(records, (list, tuple)):
        raise PolicyError("records must be a list or tuple of mappings")
    rules = tuple(_parse_rule(record, position) for position, record in enumerate(records))
    names: set[str] = set()
    for rule in rules:
        if rule.name in names:
            raise PolicyError(f"duplicate rule name {rule.name!r}")
        names.add(rule.name)
    return rules


# ---------------------------------------------------------------- internals


def _parse_rule(record: Any, position: int) -> Rule:
    if not isinstance(record, Mapping):
        raise PolicyError(f"record {position}: must be a mapping")
    _check_keys(record, {"name", "effect", "when"}, {"name", "effect"}, f"record {position}")
    name = record["name"]
    _check_name(name, f"record {position} name")
    when_raw = record.get("when")
    if when_raw is None:
        when_raw = []
    if not isinstance(when_raw, (list, tuple)):
        raise PolicyError(f"rule {name!r}: when must be a list of mappings")
    conditions = tuple(_parse_condition(item, name, i) for i, item in enumerate(when_raw))
    return Rule(name=name, effect=record["effect"], when=conditions)


def _parse_condition(item: Any, rule_name: str, position: int) -> Condition:
    where = f"rule {rule_name!r} condition {position}"
    if not isinstance(item, Mapping):
        raise PolicyError(f"{where}: must be a mapping")
    _check_keys(item, {"attribute", "op", "value"}, {"attribute", "op"}, where)
    op = item["op"]
    if not isinstance(op, str) or op not in OPERATORS:
        raise PolicyError(f"{where}: unknown operator {op!r}")
    value = item.get("value")
    if op in _SET_OPERATORS:
        if not isinstance(value, (list, tuple)):
            raise PolicyError(f"{where}: operator {op!r} needs a list of values")
        value = tuple(value)
    return Condition(attribute=item["attribute"], op=op, value=value)


def _match_rule(rule: Rule, attrs: Mapping[str, Scalar]) -> tuple[bool, str]:
    if not rule.when:
        return True, "no conditions; matches every resource"
    for cond in rule.when:
        ok, detail = _check_condition(cond, attrs)
        if not ok:
            return False, detail
    return True, f"all {len(rule.when)} condition(s) hold"


def _check_condition(cond: Condition, attrs: Mapping[str, Scalar]) -> tuple[bool, str]:
    present = cond.attribute in attrs
    if cond.op == "absent":
        return (not present), f"{cond.describe()}: " + ("attribute is missing" if not present else "attribute is present")
    if not present:
        return False, f"{cond.describe()}: attribute is missing"
    actual = attrs[cond.attribute]
    if cond.op == "exists":
        return True, f"{cond.describe()}: attribute is present"
    if cond.op == "eq":
        ok = _same_kind(actual, cond.value) and actual == cond.value
    elif cond.op == "ne":
        ok = not (_same_kind(actual, cond.value) and actual == cond.value)
    elif cond.op == "in":
        ok = any(_same_kind(actual, v) and actual == v for v in cond.value)
    else:  # not_in
        ok = not any(_same_kind(actual, v) and actual == v for v in cond.value)
    verdict = "holds" if ok else "fails"
    return ok, f"{cond.describe()}: {verdict} (actual {actual!r})"


def _same_kind(a: Scalar, b: Scalar) -> bool:
    return _kind(a) == _kind(b)


def _kind(value: Scalar) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
    return "num"


def _check_name(value: Any, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{what} must be a non-empty string")


def _check_scalar(value: Any, what: str) -> None:
    if isinstance(value, bool) or isinstance(value, str) or isinstance(value, int):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise PolicyError(f"{what} must be a finite number")
    raise PolicyError(f"{what} must be a str, bool, int or float, got {type(value).__name__}")


def _check_attributes(attributes: Any) -> Mapping[str, Scalar]:
    if not isinstance(attributes, Mapping):
        raise PolicyError("attributes must be a mapping")
    for key, value in attributes.items():
        _check_name(key, "attribute name")
        _check_scalar(value, f"attribute {key!r}")
    return attributes


def _check_keys(record: Mapping[Any, Any], allowed: set[str], required: set[str], where: str) -> None:
    for key in record:
        if not isinstance(key, str):
            raise PolicyError(f"{where}: keys must be strings")
    unknown = sorted(k for k in record if k not in allowed)
    if unknown:
        raise PolicyError(f"{where}: unknown key(s) {unknown}")
    missing = sorted(required - set(record))
    if missing:
        raise PolicyError(f"{where}: missing key(s) {missing}")

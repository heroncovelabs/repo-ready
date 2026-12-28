"""Evaluate ordered allow/deny rule tables against resource attributes.

Pure standard library (variant d28c-047).  A policy is an ordered sequence of
:class:`PolicyRule` objects.  Each rule has an ``effect`` (``"allow"`` or
``"deny"``) and a tuple of :class:`Condition` objects that must all hold for
the rule to match.  A rule without conditions matches every resource.

Evaluation is first-match: rules are tried in table order and the first rule
whose conditions all hold decides the outcome.  When no rule matches, the
``default`` effect applies.  Every decision carries a :class:`TraceStep` for
each rule that was examined, so the outcome can be explained.

Resource attributes are a mapping from attribute name to a scalar value
(``str``, ``int``, finite ``float``, ``bool`` or ``None``).  A missing
attribute never matches a condition; it is recorded in the trace instead.

Invalid rules, conditions, defaults or resources raise
:class:`PolicyError` (a ``ValueError``) rather than being guessed at.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EFFECTS",
    "OPERATORS",
    "Condition",
    "Decision",
    "PolicyError",
    "PolicyRule",
    "TraceStep",
    "evaluate",
    "evaluate_batch",
    "explain",
    "parse_rules",
]

#: Allowed rule effects.
EFFECTS = ("allow", "deny")

#: Supported condition operators.
#: ``eq``/``ne`` compare scalars of the same kind; ``in``/``not_in`` test
#: membership in a tuple of scalars; ``lt``/``le``/``gt``/``ge`` order numbers
#: or strings.
OPERATORS = ("eq", "ne", "in", "not_in", "lt", "le", "gt", "ge")

_ORDERING = ("lt", "le", "gt", "ge")
_MEMBERSHIP = ("in", "not_in")

Scalar = str | int | float | bool | None


class PolicyError(ValueError):
    """Raised for malformed rules, conditions, defaults or resources."""


def _check_scalar(value: object, where: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyError(f"{where}: float must be finite, got {value!r}")
        return
    raise PolicyError(f"{where}: unsupported value type {type(value).__name__}")


def _kind(value: Scalar) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
    return "number"


@dataclass(frozen=True)
class Condition:
    """One test ``attribute <operator> value`` on a resource attribute.

    For ``in``/``not_in`` the ``value`` is a tuple of scalars; otherwise it is
    a single scalar.  ``lt``/``le``/``gt``/``ge`` require a number or string.
    """

    attribute: str
    operator: str
    value: Scalar | tuple[Scalar, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.attribute, str) or not self.attribute:
            raise PolicyError("condition attribute must be a non-empty string")
        if not isinstance(self.operator, str) or self.operator not in OPERATORS:
            raise PolicyError(
                f"condition operator must be one of {OPERATORS}, got {self.operator!r}"
            )
        if self.operator in _MEMBERSHIP:
            if not isinstance(self.value, tuple):
                raise PolicyError(f"{self.operator} value must be a tuple of scalars")
            for item in self.value:
                _check_scalar(item, f"{self.attribute} {self.operator} item")
        else:
            if isinstance(self.value, tuple):
                raise PolicyError(f"{self.operator} value must be a scalar, not a tuple")
            _check_scalar(self.value, f"{self.attribute} {self.operator} value")
        if self.operator in _ORDERING:
            if _kind(self.value) not in ("number", "str"):  # type: ignore[arg-type]
                raise PolicyError(f"{self.operator} requires a number or string value")

    def describe(self) -> str:
        return f"{self.attribute} {self.operator} {self.value!r}"

    def test(self, resource: Mapping[str, Scalar]) -> tuple[bool, str]:
        """Return ``(matched, reason)`` for one resource."""
        if self.attribute not in resource:
            return False, f"attribute {self.attribute!r} missing"
        actual = resource[self.attribute]
        if self.operator == "eq":
            ok = _kind(actual) == _kind(self.value) and actual == self.value  # type: ignore[arg-type]
        elif self.operator == "ne":
            ok = _kind(actual) == _kind(self.value) and actual != self.value  # type: ignore[arg-type]
        elif self.operator in _MEMBERSHIP:
            present = any(
                _kind(actual) == _kind(item) and actual == item  # type: ignore[arg-type]
                for item in self.value  # type: ignore[union-attr]
            )
            ok = present if self.operator == "in" else not present
        else:
            if _kind(actual) != _kind(self.value) or _kind(actual) not in ("number", "str"):  # type: ignore[arg-type]
                return False, f"attribute {self.attribute!r} is not comparable"
            ok = {
                "lt": actual < self.value,  # type: ignore[operator]
                "le": actual <= self.value,  # type: ignore[operator]
                "gt": actual > self.value,  # type: ignore[operator]
                "ge": actual >= self.value,  # type: ignore[operator]
            }[self.operator]
        verdict = "holds" if ok else "fails"
        return ok, f"{self.describe()} {verdict} (actual {actual!r})"


@dataclass(frozen=True)
class PolicyRule:
    """A named allow/deny rule; all ``conditions`` must hold to match."""

    rule_id: str
    effect: str
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise PolicyError("rule_id must be a non-empty string")
        if not isinstance(self.effect, str) or self.effect not in EFFECTS:
            raise PolicyError(f"effect must be one of {EFFECTS}, got {self.effect!r}")
        if not isinstance(self.conditions, tuple):
            raise PolicyError(f"rule {self.rule_id!r}: conditions must be a tuple")
        for cond in self.conditions:
            if not isinstance(cond, Condition):
                raise PolicyError(f"rule {self.rule_id!r}: conditions must be Condition objects")


@dataclass(frozen=True)
class TraceStep:
    """How one examined rule fared against a resource."""

    rule_id: str
    effect: str
    matched: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    """Outcome for one resource.

    ``rule_id`` is ``None`` when the default effect applied.  ``trace`` lists
    the examined rules in table order, ending with the matching rule if any.
    """

    effect: str
    rule_id: str | None
    trace: tuple[TraceStep, ...]

    @property
    def used_default(self) -> bool:
        return self.rule_id is None


def _validate_table(rules: Sequence[PolicyRule]) -> tuple[PolicyRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise PolicyError("rules must be a sequence of PolicyRule objects")
    seen: set[str] = set()
    for rule in rules:
        if not isinstance(rule, PolicyRule):
            raise PolicyError("rules must contain only PolicyRule objects")
        if rule.rule_id in seen:
            raise PolicyError(f"duplicate rule_id {rule.rule_id!r}")
        seen.add(rule.rule_id)
    return tuple(rules)


def _validate_resource(resource: object) -> Mapping[str, Scalar]:
    if not isinstance(resource, Mapping):
        raise PolicyError("resource must be a mapping of attribute names to scalars")
    for key, value in resource.items():
        if not isinstance(key, str) or not key:
            raise PolicyError("resource attribute names must be non-empty strings")
        _check_scalar(value, f"resource attribute {key!r}")
    return resource


def evaluate(
    rules: Sequence[PolicyRule],
    resource: Mapping[str, Scalar],
    default: str = "deny",
) -> Decision:
    """Apply the first matching rule to ``resource``; fall back to ``default``."""
    table = _validate_table(rules)
    attrs = _validate_resource(resource)
    if not isinstance(default, str) or default not in EFFECTS:
        raise PolicyError(f"default must be one of {EFFECTS}, got {default!r}")

    trace: list[TraceStep] = []
    for rule in table:
        reasons: list[str] = []
        matched = True
        for cond in rule.conditions:
            ok, reason = cond.test(attrs)
            reasons.append(reason)
            if not ok:
                matched = False
                break
        trace.append(TraceStep(rule.rule_id, rule.effect, matched, tuple(reasons)))
        if matched:
            return Decision(rule.effect, rule.rule_id, tuple(trace))
    return Decision(default, None, tuple(trace))


def evaluate_batch(
    rules: Sequence[PolicyRule],
    resources: Sequence[Mapping[str, Scalar]],
    default: str = "deny",
) -> tuple[tuple[str, Decision], ...]:
    """Evaluate many resources, each carrying a non-empty string ``id``.

    Returns ``(resource_id, decision)`` pairs sorted by resource id.  Duplicate
    ids are rejected so the result is unambiguous.
    """
    if isinstance(resources, (str, bytes)) or not isinstance(resources, Sequence):
        raise PolicyError("resources must be a sequence of mappings")
    _validate_table(rules)
    results: dict[str, Decision] = {}
    for resource in resources:
        attrs = _validate_resource(resource)
        if "id" not in attrs or not isinstance(attrs["id"], str) or not attrs["id"]:
            raise PolicyError("each resource needs a non-empty string 'id'")
        rid = attrs["id"]
        if rid in results:
            raise PolicyError(f"duplicate resource id {rid!r}")
        results[rid] = evaluate(rules, attrs, default)
    return tuple(sorted(results.items(), key=lambda item: item[0]))


def explain(decision: Decision) -> str:
    """Render a decision and its trace as deterministic plain text."""
    if not isinstance(decision, Decision):
        raise PolicyError("explain expects a Decision")
    lines = []
    for step in decision.trace:
        status = "MATCH" if step.matched else "skip"
        lines.append(f"{step.rule_id}: {status} ({step.effect})")
        for reason in step.reasons:
            lines.append(f"  - {reason}")
    if decision.rule_id is None:
        lines.append(f"no rule matched; default {decision.effect}")
    else:
        lines.append(f"decision: {decision.effect} by {decision.rule_id}")
    return "\n".join(lines)


_RULE_KEYS = frozenset({"id", "effect", "conditions"})
_COND_KEYS = frozenset({"attribute", "operator", "value"})


def parse_rules(records: Sequence[Mapping[str, object]]) -> tuple[PolicyRule, ...]:
    """Build rules from plain mappings, e.g. loaded from JSON or TOML.

    Each record needs ``id`` and ``effect``; ``conditions`` is optional and is
    a list of mappings with ``attribute``, ``operator`` and ``value``.  Lists
    given as ``value`` for ``in``/``not_in`` become tuples.  Unknown keys are
    rejected.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise PolicyError("records must be a sequence of mappings")
    rules: list[PolicyRule] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise PolicyError("each rule record must be a mapping")
        unknown = set(record) - _RULE_KEYS
        if unknown:
            raise PolicyError(f"unknown rule keys: {sorted(map(str, unknown))}")
        if "id" not in record or "effect" not in record:
            raise PolicyError("rule records need 'id' and 'effect'")
        raw_conds = record.get("conditions", [])
        if isinstance(raw_conds, (str, bytes)) or not isinstance(raw_conds, Sequence):
            raise PolicyError("rule 'conditions' must be a list of mappings")
        conditions: list[Condition] = []
        for raw in raw_conds:
            if not isinstance(raw, Mapping):
                raise PolicyError("each condition must be a mapping")
            unknown = set(raw) - _COND_KEYS
            if unknown:
                raise PolicyError(f"unknown condition keys: {sorted(map(str, unknown))}")
            if not all(k in raw for k in _COND_KEYS):
                raise PolicyError("conditions need 'attribute', 'operator' and 'value'")
            value = raw["value"]
            op = raw["operator"]
            if isinstance(value, list):
                if op not in _MEMBERSHIP:
                    raise PolicyError(f"list value only allowed for {_MEMBERSHIP}")
                value = tuple(value)
            conditions.append(Condition(raw["attribute"], op, value))  # type: ignore[arg-type]
        rules.append(PolicyRule(record["id"], record["effect"], tuple(conditions)))  # type: ignore[arg-type]
    return _validate_table(rules)

"""Diff desired versus observed managed host inventories into reconcile actions.

An inventory maps host identifiers to flat attribute mappings, for example::

    {"web-01": {"role": "web", "os": "debian-12", "cpus": 4}}

``diff_inventories(desired, observed)`` compares the two inventories and emits
one :class:`ReconcileAction` per host that needs work:

- ``"create"``: the host is desired but not observed;
- ``"update"``: the host is on both sides but attributes differ; the action
  carries one :class:`AttributeChange` per differing attribute;
- ``"remove"``: the host is observed but not desired.  Pass ``prune=False`` to
  leave such hosts alone and emit no ``remove`` actions.

Attribute values must be JSON-style scalars (``str``, ``int``, ``float``,
``bool`` or ``None``).  Values compare by type as well as value, so ``1``,
``1.0``, ``True`` and ``"1"`` are all distinct.  Non-finite floats are
rejected because they never compare equal to themselves.

The output is deterministic: actions are ordered ``create``, ``update``,
``remove`` and by host identifier within each group, and attribute changes are
sorted by attribute name.  :func:`render_actions` writes plain-text lines and
:func:`summarize_actions` counts actions per kind.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ACTION_KINDS",
    "ActionKind",
    "AttributeChange",
    "AttributeValue",
    "CREATE",
    "REMOVE",
    "ReconcileAction",
    "UPDATE",
    "diff_inventories",
    "render_actions",
    "summarize_actions",
]

CREATE: Literal["create"] = "create"
UPDATE: Literal["update"] = "update"
REMOVE: Literal["remove"] = "remove"

ActionKind = Literal["create", "update", "remove"]
AttributeValue = Union[str, int, float, bool, None]

ACTION_KINDS: tuple[ActionKind, ...] = (CREATE, UPDATE, REMOVE)
_ACTION_RANK = {kind: rank for rank, kind in enumerate(ACTION_KINDS)}
_SCALAR_TYPES = (str, int, float, bool, type(None))
_ABSENT = object()


@dataclass(frozen=True)
class AttributeChange:
    """One attribute that must change for a host to match its desired state.

    ``desired`` is ``None`` when the attribute should be dropped and
    ``observed`` is ``None`` when it is not yet set; ``present_desired`` and
    ``present_observed`` say which sides actually hold the attribute, since a
    present value may itself be ``None``.
    """

    attribute: str
    desired: AttributeValue = None
    observed: AttributeValue = None
    present_desired: bool = True
    present_observed: bool = True


@dataclass(frozen=True)
class ReconcileAction:
    """A single reconcile step for one host.

    ``attributes`` holds the full desired attributes for ``create`` and the
    full observed attributes for ``remove``, as sorted ``(name, value)`` pairs;
    it is empty for ``update``, whose differences live in ``changes``.
    """

    host: str
    kind: ActionKind
    attributes: tuple[tuple[str, AttributeValue], ...] = ()
    changes: tuple[AttributeChange, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _ACTION_RANK:
            raise ValueError(f"unknown reconcile action kind: {self.kind!r}")


def diff_inventories(
    desired: Mapping[str, Mapping[str, AttributeValue]],
    observed: Mapping[str, Mapping[str, AttributeValue]],
    *,
    prune: bool = True,
) -> list[ReconcileAction]:
    """Return the reconcile actions that turn ``observed`` into ``desired``.

    Hosts whose attributes already match produce no action.  Observed-only
    hosts produce ``remove`` actions unless ``prune`` is false.

    Raises :class:`TypeError` when an inventory, host entry, host identifier,
    attribute name or attribute value has the wrong type, and
    :class:`ValueError` when a host identifier or attribute name is blank or
    padded with whitespace, or an attribute value is a non-finite float.
    """
    if not isinstance(prune, bool):
        raise TypeError("prune must be a bool")
    wanted = _validate_inventory(desired, "desired")
    actual = _validate_inventory(observed, "observed")

    actions: list[ReconcileAction] = []
    for host in sorted(wanted.keys() | actual.keys()):
        if host not in actual:
            actions.append(
                ReconcileAction(host, CREATE, attributes=_sorted_items(wanted[host]))
            )
        elif host not in wanted:
            if prune:
                actions.append(
                    ReconcileAction(
                        host, REMOVE, attributes=_sorted_items(actual[host])
                    )
                )
        else:
            changes = _diff_attributes(wanted[host], actual[host])
            if changes:
                actions.append(ReconcileAction(host, UPDATE, changes=changes))
    actions.sort(key=lambda action: (_ACTION_RANK[action.kind], action.host))
    return actions


def summarize_actions(actions: Sequence[ReconcileAction]) -> dict[str, int]:
    """Count ``actions`` per kind, always including every kind and ``total``."""
    counts = {kind: 0 for kind in ACTION_KINDS}
    for action in actions:
        if not isinstance(action, ReconcileAction):
            raise TypeError("actions must contain ReconcileAction items")
        counts[action.kind] += 1
    counts["total"] = len(actions)
    return counts


def render_actions(actions: Sequence[ReconcileAction]) -> str:
    """Render ``actions`` as plain-text lines ending with a summary line.

    Each action starts with ``<kind> <host>``; attribute lines are indented
    and values are shown with ``repr`` so types stay visible.  An empty plan
    renders as ``no reconcile actions``.
    """
    summary = summarize_actions(actions)
    if not actions:
        return "no reconcile actions\n"
    lines: list[str] = []
    for action in actions:
        lines.append(f"{action.kind} {action.host}")
        for name, value in action.attributes:
            lines.append(f"  {name} = {value!r}")
        for change in action.changes:
            lines.append(f"  {change.attribute}: {_describe(change)}")
    lines.append(
        "summary: "
        + ", ".join(f"{kind}={summary[kind]}" for kind in ACTION_KINDS)
        + f", total={summary['total']}"
    )
    return "\n".join(lines) + "\n"


def _describe(change: AttributeChange) -> str:
    if not change.present_observed:
        return f"set {change.desired!r}"
    if not change.present_desired:
        return f"unset (was {change.observed!r})"
    return f"{change.observed!r} -> {change.desired!r}"


def _diff_attributes(
    wanted: Mapping[str, AttributeValue],
    actual: Mapping[str, AttributeValue],
) -> tuple[AttributeChange, ...]:
    changes: list[AttributeChange] = []
    for name in sorted(wanted.keys() | actual.keys()):
        want = wanted.get(name, _ABSENT)
        have = actual.get(name, _ABSENT)
        if want is not _ABSENT and have is not _ABSENT and _same(want, have):
            continue
        changes.append(
            AttributeChange(
                attribute=name,
                desired=None if want is _ABSENT else want,
                observed=None if have is _ABSENT else have,
                present_desired=want is not _ABSENT,
                present_observed=have is not _ABSENT,
            )
        )
    return tuple(changes)


def _same(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


def _sorted_items(
    attributes: Mapping[str, AttributeValue],
) -> tuple[tuple[str, AttributeValue], ...]:
    return tuple(sorted(attributes.items()))


def _validate_inventory(
    inventory: object, label: str
) -> dict[str, dict[str, AttributeValue]]:
    if not isinstance(inventory, Mapping):
        raise TypeError(f"{label} inventory must be a mapping")
    result: dict[str, dict[str, AttributeValue]] = {}
    for host, attributes in inventory.items():
        _check_name(host, f"{label} host identifier")
        if not isinstance(attributes, Mapping):
            raise TypeError(f"{label} host {host!r} attributes must be a mapping")
        checked: dict[str, AttributeValue] = {}
        for name, value in attributes.items():
            _check_name(name, f"{label} host {host!r} attribute name")
            if not isinstance(value, _SCALAR_TYPES):
                raise TypeError(
                    f"{label} host {host!r} attribute {name!r} has unsupported "
                    f"type {type(value).__name__!r}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(
                    f"{label} host {host!r} attribute {name!r} must be finite"
                )
            checked[name] = value
        result[host] = checked
    return result


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__!r}")
    if not value or value != value.strip():
        raise ValueError(f"{what} must be non-empty without surrounding whitespace")

"""Validate one-UID multi-worker fleet rosters and flag redundant UID slots.

A fleet runs many workers behind a single registered UID per subnet.  Each
roster entry (:class:`WorkerSlot`) binds one worker to the ``(netuid, uid)``
slot it serves and the hotkey registered on that slot.

:func:`parse_roster` turns JSON-like mappings into validated slots and raises
:class:`RosterError` for malformed input: wrong types, blank identifiers,
negative or out-of-range numbers, duplicate worker ids, a slot claimed by two
hotkeys, or one hotkey registered on two slots of the same subnet.

:func:`consolidate` then groups a valid roster by subnet.  When a subnet holds
more than one UID, the slot serving the most workers (lowest UID on ties) is
kept and every other slot is flagged as a redundant registration whose
workers should move onto the kept slot.  The result is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DEFAULT_MAX_UIDS = 256
SIGNATURE = "The Ormas team"

_FIELDS = ("worker_id", "netuid", "uid", "hotkey")


class RosterError(ValueError):
    """Raised when a fleet roster is malformed or internally inconsistent."""


@dataclass(frozen=True, order=True)
class WorkerSlot:
    """One worker and the subnet UID slot it serves."""

    netuid: int
    uid: int
    worker_id: str
    hotkey: str

    def __post_init__(self) -> None:
        _require_text("worker_id", self.worker_id)
        _require_text(f"worker {self.worker_id!r}: hotkey", self.hotkey)
        _require_index(f"worker {self.worker_id!r}: netuid", self.netuid)
        _require_index(f"worker {self.worker_id!r}: uid", self.uid)
        object.__setattr__(self, "worker_id", self.worker_id.strip())
        object.__setattr__(self, "hotkey", self.hotkey.strip())


@dataclass(frozen=True)
class SubnetConsolidation:
    """Consolidation outcome for a single subnet of the fleet."""

    netuid: int
    keep_uid: int
    keep_hotkey: str
    workers: tuple[str, ...]
    redundant_uids: tuple[int, ...]
    workers_to_move: tuple[str, ...]

    @property
    def is_consolidated(self) -> bool:
        """True when the subnet already runs on exactly one UID."""
        return not self.redundant_uids


@dataclass(frozen=True)
class ConsolidationPlan:
    """Per-subnet consolidation outcomes, ordered by ``netuid``."""

    subnets: tuple[SubnetConsolidation, ...]

    @property
    def is_consolidated(self) -> bool:
        """True when every subnet runs on exactly one UID."""
        return all(subnet.is_consolidated for subnet in self.subnets)

    @property
    def redundant_slot_count(self) -> int:
        """Number of UID registrations that can be released."""
        return sum(len(subnet.redundant_uids) for subnet in self.subnets)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the plan."""
        return {
            "is_consolidated": self.is_consolidated,
            "redundant_slot_count": self.redundant_slot_count,
            "subnets": [
                {
                    "netuid": subnet.netuid,
                    "keep_uid": subnet.keep_uid,
                    "keep_hotkey": subnet.keep_hotkey,
                    "workers": list(subnet.workers),
                    "redundant_uids": list(subnet.redundant_uids),
                    "workers_to_move": list(subnet.workers_to_move),
                }
                for subnet in self.subnets
            ],
        }

    def render_markdown(self) -> str:
        """Render a short Markdown summary signed by the team."""
        lines = ["# Subnet UID slot consolidation", ""]
        if not self.subnets:
            lines.append("Roster is empty; nothing to consolidate.")
        for subnet in self.subnets:
            if subnet.is_consolidated:
                lines.append(
                    f"- netuid {subnet.netuid}: OK, uid {subnet.keep_uid} "
                    f"serves {len(subnet.workers)} worker(s)"
                )
            else:
                redundant = ", ".join(str(uid) for uid in subnet.redundant_uids)
                moving = ", ".join(subnet.workers_to_move)
                lines.append(
                    f"- netuid {subnet.netuid}: keep uid {subnet.keep_uid}; "
                    f"redundant uid(s) {redundant}; move {moving}"
                )
        lines.extend(["", f"Signed, {SIGNATURE}", ""])
        return "\n".join(lines)


def parse_roster(
    records: Iterable[Mapping[str, object]], *, max_uids: int = DEFAULT_MAX_UIDS
) -> tuple[WorkerSlot, ...]:
    """Validate raw roster records and return slots sorted deterministically.

    Each record must be a mapping with exactly the keys ``worker_id``,
    ``netuid``, ``uid`` and ``hotkey``.  UIDs must be below ``max_uids``.
    """
    if isinstance(max_uids, bool) or not isinstance(max_uids, int) or max_uids < 1:
        raise RosterError("max_uids must be a positive integer")
    if isinstance(records, (str, bytes, Mapping)):
        raise RosterError("roster must be a sequence of mappings")
    try:
        items = list(records)
    except TypeError:
        raise RosterError("roster must be a sequence of mappings") from None

    slots: list[WorkerSlot] = []
    for index, record in enumerate(items):
        if not isinstance(record, Mapping):
            raise RosterError(f"record {index}: expected a mapping")
        keys = set(record)
        missing = sorted(set(_FIELDS) - keys)
        unknown = sorted(str(key) for key in keys - set(_FIELDS))
        if missing:
            raise RosterError(f"record {index}: missing field(s) {', '.join(missing)}")
        if unknown:
            raise RosterError(f"record {index}: unknown field(s) {', '.join(unknown)}")
        slot = WorkerSlot(
            netuid=record["netuid"],  # type: ignore[arg-type]
            uid=record["uid"],  # type: ignore[arg-type]
            worker_id=record["worker_id"],  # type: ignore[arg-type]
            hotkey=record["hotkey"],  # type: ignore[arg-type]
        )
        if slot.uid >= max_uids:
            raise RosterError(
                f"worker {slot.worker_id!r}: uid {slot.uid} must be below {max_uids}"
            )
        slots.append(slot)

    _check_consistency(slots)
    return tuple(sorted(slots))


def consolidate(slots: Iterable[WorkerSlot]) -> ConsolidationPlan:
    """Group validated slots by subnet and flag redundant UID registrations."""
    roster = list(slots)
    for slot in roster:
        if not isinstance(slot, WorkerSlot):
            raise RosterError("consolidate expects WorkerSlot entries")
    _check_consistency(roster)

    by_subnet: dict[int, dict[int, list[WorkerSlot]]] = {}
    for slot in roster:
        by_subnet.setdefault(slot.netuid, {}).setdefault(slot.uid, []).append(slot)

    subnets = []
    for netuid in sorted(by_subnet):
        uids = by_subnet[netuid]
        keep_uid = min(uids, key=lambda uid: (-len(uids[uid]), uid))
        redundant = tuple(sorted(uid for uid in uids if uid != keep_uid))
        subnets.append(
            SubnetConsolidation(
                netuid=netuid,
                keep_uid=keep_uid,
                keep_hotkey=uids[keep_uid][0].hotkey,
                workers=tuple(sorted(slot.worker_id for slot in uids[keep_uid])),
                redundant_uids=redundant,
                workers_to_move=tuple(
                    sorted(slot.worker_id for uid in redundant for slot in uids[uid])
                ),
            )
        )
    return ConsolidationPlan(subnets=tuple(subnets))


def _check_consistency(slots: Iterable[WorkerSlot]) -> None:
    seen_workers: set[str] = set()
    hotkey_by_slot: dict[tuple[int, int], str] = {}
    slot_by_hotkey: dict[tuple[int, str], int] = {}
    for slot in slots:
        if slot.worker_id in seen_workers:
            raise RosterError(f"duplicate worker_id {slot.worker_id!r}")
        seen_workers.add(slot.worker_id)

        hotkey = hotkey_by_slot.setdefault((slot.netuid, slot.uid), slot.hotkey)
        if hotkey != slot.hotkey:
            raise RosterError(
                f"netuid {slot.netuid} uid {slot.uid} is claimed by two hotkeys"
            )
        uid = slot_by_hotkey.setdefault((slot.netuid, slot.hotkey), slot.uid)
        if uid != slot.uid:
            raise RosterError(
                f"netuid {slot.netuid}: hotkey {slot.hotkey!r} is registered "
                f"on uids {min(uid, slot.uid)} and {max(uid, slot.uid)}"
            )


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RosterError(f"{name} must be a non-empty string")


def _require_index(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RosterError(f"{name} must be an integer")
    if value < 0:
        raise RosterError(f"{name} must be non-negative")

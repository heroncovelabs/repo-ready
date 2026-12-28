"""Simulate bounded multi-tier worker queues with priority weights.

Each tier is a bounded FIFO queue with a positive integer priority weight and
a capacity.  :func:`simulate_queues` takes the tier configuration and the
current depth of each queue and estimates, without any I/O or randomness:

* the weighted service share of every tier (``weight / total weight``);
* the drain time of every tier when the active (non-empty) tiers split a
  server of ``service_rate`` items per second in proportion to their weights;
* the overall drain time of the whole server;
* which tiers are *starved*, i.e. non-empty tiers whose drain time exceeds
  ``starvation_seconds``.

Only the Python standard library is used.  Invalid input raises
:class:`TypeError` (wrong type) or :class:`ValueError` (bad value) with a
message naming the offending field.  Output ordering is deterministic: tiers
are reported sorted by name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DEFAULT_STARVATION_SECONDS = 60.0

_TIER_KEYS = frozenset({"name", "weight", "capacity"})


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    return value


def _require_rate(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field_name} must be a finite number > 0, got {value!r}")
    return number


@dataclass(frozen=True)
class TierConfig:
    """Static configuration of one bounded queue tier."""

    name: str
    weight: int
    capacity: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"tier name must be a str, got {type(self.name).__name__}")
        if not self.name.strip():
            raise ValueError("tier name must be a non-empty string")
        weight = _require_int(self.weight, "weight")
        if weight < 1:
            raise ValueError(f"weight must be >= 1 for tier {self.name!r}, got {weight}")
        capacity = _require_int(self.capacity, "capacity")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1 for tier {self.name!r}, got {capacity}")


@dataclass(frozen=True)
class TierReport:
    """Simulation result for one tier."""

    name: str
    weight: int
    capacity: int
    depth: int
    share: float
    drain_seconds: float
    starved: bool


@dataclass(frozen=True)
class QueueReport:
    """Simulation result for all tiers, sorted by tier name."""

    tiers: tuple[TierReport, ...]
    total_depth: int
    drain_seconds: float
    starved_tiers: tuple[str, ...]


def parse_tier(record: Mapping[str, object]) -> TierConfig:
    """Build a :class:`TierConfig` from a ``{"name", "weight", "capacity"}`` mapping.

    Missing or unknown keys raise :class:`ValueError`.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"tier record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(_TIER_KEYS - keys)
    if missing:
        raise ValueError(f"tier record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - _TIER_KEYS)
    if unknown:
        raise ValueError(f"tier record has unknown keys: {', '.join(unknown)}")
    return TierConfig(name=record["name"], weight=record["weight"], capacity=record["capacity"])  # type: ignore[arg-type]


def simulate_queues(
    tiers: Iterable[TierConfig | Mapping[str, object]],
    depths: Mapping[str, int] | None = None,
    *,
    service_rate: float,
    starvation_seconds: float = DEFAULT_STARVATION_SECONDS,
) -> QueueReport:
    """Estimate drain times and starvation for bounded weighted tiers.

    ``depths`` maps tier names to their current number of queued items; tiers
    missing from it are treated as empty.  Names in ``depths`` that match no
    tier, and depths outside ``0..capacity``, raise :class:`ValueError`.

    ``service_rate`` is the server throughput in items per second.  Non-empty
    tiers share it in proportion to their weights, so a tier's drain time is
    ``depth / (service_rate * weight / active_weight)``.  A non-empty tier is
    starved when that drain time is greater than ``starvation_seconds``.
    """
    configs: list[TierConfig] = []
    for tier in tiers:
        if isinstance(tier, TierConfig):
            configs.append(tier)
        elif isinstance(tier, Mapping):
            configs.append(parse_tier(tier))
        else:
            raise TypeError(f"tier must be a TierConfig or mapping, got {type(tier).__name__}")

    names = [config.name for config in configs]
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"duplicate tier names: {', '.join(duplicates)}")

    rate = _require_rate(service_rate, "service_rate")
    if isinstance(starvation_seconds, bool) or not isinstance(starvation_seconds, (int, float)):
        raise TypeError(
            f"starvation_seconds must be a number, got {type(starvation_seconds).__name__}"
        )
    threshold = float(starvation_seconds)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"starvation_seconds must be a finite number >= 0, got {starvation_seconds!r}")

    depth_map: Mapping[str, int] = depths if depths is not None else {}
    if not isinstance(depth_map, Mapping):
        raise TypeError(f"depths must be a mapping, got {type(depth_map).__name__}")
    unknown_names = sorted(str(name) for name in depth_map if name not in names)
    if unknown_names:
        raise ValueError(f"depths reference unknown tiers: {', '.join(unknown_names)}")

    resolved: list[tuple[TierConfig, int]] = []
    for config in sorted(configs, key=lambda c: c.name):
        depth = _require_int(depth_map.get(config.name, 0), f"depth for tier {config.name!r}")
        if depth < 0 or depth > config.capacity:
            raise ValueError(
                f"depth for tier {config.name!r} must be within 0..{config.capacity}, got {depth}"
            )
        resolved.append((config, depth))

    total_weight = sum(config.weight for config, _ in resolved)
    active_weight = sum(config.weight for config, depth in resolved if depth > 0)
    total_depth = sum(depth for _, depth in resolved)

    reports: list[TierReport] = []
    for config, depth in resolved:
        share = config.weight / total_weight if total_weight else 0.0
        if depth == 0:
            drain = 0.0
        else:
            allocated = rate * config.weight / active_weight
            drain = depth / allocated
        starved = depth > 0 and drain > threshold
        reports.append(
            TierReport(
                name=config.name,
                weight=config.weight,
                capacity=config.capacity,
                depth=depth,
                share=share,
                drain_seconds=drain,
                starved=starved,
            )
        )

    return QueueReport(
        tiers=tuple(reports),
        total_depth=total_depth,
        drain_seconds=total_depth / rate,
        starved_tiers=tuple(report.name for report in reports if report.starved),
    )

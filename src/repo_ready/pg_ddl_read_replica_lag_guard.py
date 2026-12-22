"""Route PostgreSQL read queries to the primary or a replica by freshness.

Each :class:`ReadQuery` states how stale its results may be
(``freshness_budget_s``, in seconds; ``math.inf`` means any staleness is
acceptable).  Each :class:`ReplicaLag` reports the replication lag measured on
one replica, or ``None`` when the lag is unknown.  :func:`classify_reads`
returns one :class:`ReadRoute` per query, in query-name order:

* ``primary-required`` when the query needs read-your-writes consistency,
  touches a table with DDL in flight (replicas may not have replayed the
  schema change yet), or no replica has a known lag within its budget;
* ``replica-safe`` otherwise, naming the least-lagged eligible replica (ties
  broken by replica name).

The classification is pure and deterministic; invalid input raises
:class:`ReplicaLagGuardError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar

_T = TypeVar("_T")

PRIMARY_REQUIRED = "primary-required"
REPLICA_SAFE = "replica-safe"


class ReplicaLagGuardError(ValueError):
    """Raised for malformed queries, lag measurements or table names."""


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReplicaLagGuardError(f"{what} must be a non-empty string")
    return value.strip()


def _check_seconds(value: object, what: str, *, allow_inf: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplicaLagGuardError(f"{what} must be a number of seconds")
    seconds = float(value)
    if math.isnan(seconds) or seconds < 0:
        raise ReplicaLagGuardError(f"{what} must be a non-negative number, got {value!r}")
    if math.isinf(seconds) and not allow_inf:
        raise ReplicaLagGuardError(f"{what} must be finite")
    return seconds


def _normalize_tables(tables: Iterable[str], what: str) -> frozenset[str]:
    if isinstance(tables, str):
        raise ReplicaLagGuardError(f"{what} must be a collection of table names")
    try:
        items = tuple(tables)
    except TypeError:
        raise ReplicaLagGuardError(f"{what} must be a collection of table names") from None
    return frozenset(_check_name(table, f"{what} entry").lower() for table in items)


@dataclass(frozen=True)
class ReadQuery:
    """A read query and the staleness it tolerates.

    ``tables`` are normalized to a lower-cased frozenset at construction.
    """

    name: str
    freshness_budget_s: float
    tables: frozenset[str] = frozenset()
    read_your_writes: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _check_name(self.name, "query name"))
        budget = _check_seconds(
            self.freshness_budget_s,
            f"query {self.name!r} freshness_budget_s",
            allow_inf=True,
        )
        object.__setattr__(self, "freshness_budget_s", budget)
        tables = _normalize_tables(self.tables, f"query {self.name!r} tables")
        object.__setattr__(self, "tables", tables)
        if not isinstance(self.read_your_writes, bool):
            raise ReplicaLagGuardError(f"query {self.name!r} read_your_writes must be a bool")


@dataclass(frozen=True)
class ReplicaLag:
    """Measured replication lag for one replica; ``None`` means unknown."""

    replica: str
    lag_s: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "replica", _check_name(self.replica, "replica name"))
        if self.lag_s is not None:
            lag = _check_seconds(self.lag_s, f"replica {self.replica!r} lag_s", allow_inf=False)
            object.__setattr__(self, "lag_s", lag)


@dataclass(frozen=True)
class ReadRoute:
    """Routing decision for one query."""

    query: str
    decision: str
    replica: str | None
    reason: str

    @property
    def replica_safe(self) -> bool:
        return self.decision == REPLICA_SAFE


def classify_read(
    query: ReadQuery,
    lags: Iterable[ReplicaLag],
    ddl_tables: Iterable[str] = (),
) -> ReadRoute:
    """Classify a single query; see :func:`classify_reads`."""
    return classify_reads([query], lags, ddl_tables)[0]


def classify_reads(
    queries: Iterable[ReadQuery],
    lags: Iterable[ReplicaLag],
    ddl_tables: Iterable[str] = (),
) -> tuple[ReadRoute, ...]:
    """Classify every query as primary-required or replica-safe.

    Query names and replica names must each be unique.  ``ddl_tables`` names
    tables with schema changes in flight; reads touching them stay on the
    primary regardless of lag.
    """
    query_list = _unique(queries, ReadQuery, "name", "query")
    lag_list = _unique(lags, ReplicaLag, "replica", "replica")
    in_flight = _normalize_tables(ddl_tables, "ddl_tables")
    known = sorted(
        (lag for lag in lag_list if lag.lag_s is not None),
        key=lambda lag: (lag.lag_s, lag.replica),
    )
    return tuple(
        _route(query, known, bool(lag_list), in_flight)
        for query in sorted(query_list, key=lambda query: query.name)
    )


def _unique(items: Iterable[_T], kind: type[_T], attr: str, what: str) -> list[_T]:
    if isinstance(items, (str, bytes)):
        raise ReplicaLagGuardError(f"{what} collection must be iterable")
    try:
        result = list(items)
    except TypeError:
        raise ReplicaLagGuardError(f"{what} collection must be iterable") from None
    seen: set[str] = set()
    for item in result:
        if not isinstance(item, kind):
            raise ReplicaLagGuardError(f"expected {kind.__name__}, got {type(item).__name__}")
        key = getattr(item, attr)
        if key in seen:
            raise ReplicaLagGuardError(f"duplicate {what} {key!r}")
        seen.add(key)
    return result


def _route(
    query: ReadQuery,
    known: list[ReplicaLag],
    any_replicas: bool,
    in_flight: frozenset[str],
) -> ReadRoute:
    def primary(reason: str) -> ReadRoute:
        return ReadRoute(query.name, PRIMARY_REQUIRED, None, reason)

    if query.read_your_writes:
        return primary("query requires read-your-writes consistency")
    blocked = sorted(query.tables & in_flight)
    if blocked:
        return primary(f"DDL in flight on: {', '.join(blocked)}")
    if not any_replicas:
        return primary("no replicas configured")
    if not known:
        return primary("replication lag unknown on every replica")
    best = known[0]
    lag = best.lag_s if best.lag_s is not None else math.inf
    budget = query.freshness_budget_s
    budget_text = "unbounded" if math.isinf(budget) else f"{budget:g}s"
    if lag <= budget:
        return ReadRoute(
            query.name,
            REPLICA_SAFE,
            best.replica,
            f"lag {lag:g}s within budget {budget_text}",
        )
    return primary(f"lowest known lag {lag:g}s exceeds budget {budget_text}")

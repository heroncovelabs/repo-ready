"""Plan per-endpoint ``SET LOCAL statement_timeout`` budgets by latency class.

Pure standard library.  :func:`plan_statement_timeouts` takes an iterable of
endpoints and assigns each one a PostgreSQL ``statement_timeout`` budget,
in milliseconds, from the endpoint's route latency class.  An endpoint is a
mapping with:

``route`` (required)
    ``"<METHOD> <path>"``, for example ``"GET /users/{id}"``.  The method
    is one of :data:`HTTP_METHODS` (case-insensitive, emitted upper-case)
    and the path must start with ``/`` and contain no whitespace.
``latency_class`` (required)
    A key of the budget table: :data:`DEFAULT_CLASS_BUDGETS_MS`, merged with
    the ``budgets`` argument (case-insensitive).
``timeout_ms`` (optional)
    An explicit budget that replaces the class budget for this endpoint.
``observed_p99_ms`` (optional)
    The endpoint's observed p99 latency.  When it meets or exceeds the
    assigned budget, the endpoint is planned anyway and a warning is
    attached, since the timeout would cancel ordinary requests.

Every budget must be an integer in ``[MIN_TIMEOUT_MS, MAX_TIMEOUT_MS]``
(PostgreSQL treats ``0`` as "no timeout", so it is rejected).  Malformed
input raises :class:`TypeError` (wrong type) or :class:`ValueError` (bad
value, unknown class, duplicate route).  Results are sorted by path, then
method, so the plan depends only on its input.  :func:`render_sql` emits the
plan as a SQL script of one commented ``SET LOCAL`` statement per endpoint,
for use at the start of each endpoint's transaction.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_CLASS_BUDGETS_MS",
    "HTTP_METHODS",
    "MAX_TIMEOUT_MS",
    "MIN_TIMEOUT_MS",
    "EndpointTimeout",
    "TimeoutPlan",
    "format_set_local",
    "parse_route",
    "plan_statement_timeouts",
    "render_sql",
]

MIN_TIMEOUT_MS = 1
MAX_TIMEOUT_MS = 2_147_483_647  # PostgreSQL's upper bound for statement_timeout

DEFAULT_CLASS_BUDGETS_MS: Mapping[str, int] = {
    "realtime": 250,
    "interactive": 1_000,
    "standard": 5_000,
    "batch": 60_000,
}

HTTP_METHODS = ("DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT")

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EndpointTimeout:
    """The planned ``statement_timeout`` for one endpoint."""

    method: str
    path: str
    latency_class: str
    timeout_ms: int
    overridden: bool
    observed_p99_ms: int | None
    warnings: tuple[str, ...]

    @property
    def route(self) -> str:
        return f"{self.method} {self.path}"

    @property
    def statement(self) -> str:
        return format_set_local(self.timeout_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "latency_class": self.latency_class,
            "timeout_ms": self.timeout_ms,
            "overridden": self.overridden,
            "observed_p99_ms": self.observed_p99_ms,
            "statement": self.statement,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class TimeoutPlan:
    """All planned endpoints plus the class budget table that produced them."""

    endpoints: tuple[EndpointTimeout, ...]
    class_budgets_ms: tuple[tuple[str, int], ...]

    @property
    def ok(self) -> bool:
        """True when no endpoint carries a warning."""
        return not any(endpoint.warnings for endpoint in self.endpoints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "class_budgets_ms": dict(self.class_budgets_ms),
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
        }


def format_set_local(timeout_ms: int) -> str:
    """Return the ``SET LOCAL statement_timeout`` statement for ``timeout_ms``."""
    _check_budget(timeout_ms, "timeout_ms")
    return f"SET LOCAL statement_timeout = '{timeout_ms}ms';"


def parse_route(route: str) -> tuple[str, str]:
    """Split ``"GET /path"`` into an upper-case method and a path."""
    if not isinstance(route, str):
        raise TypeError(f"route must be a string, got {type(route).__name__}")
    parts = route.split()
    if len(parts) != 2:
        raise ValueError(f"route must be '<METHOD> <path>', got {route!r}")
    method, path = parts[0].upper(), parts[1]
    if method not in HTTP_METHODS:
        raise ValueError(f"unsupported HTTP method {parts[0]!r} in route {route!r}")
    if not path.startswith("/"):
        raise ValueError(f"route path must start with '/', got {path!r}")
    return method, path


def plan_statement_timeouts(
    endpoints: Iterable[Mapping[str, Any]],
    *,
    budgets: Mapping[str, int] | None = None,
) -> TimeoutPlan:
    """Assign a ``statement_timeout`` budget to every endpoint.

    ``budgets`` adds latency classes or replaces default class budgets.
    """
    table = _merge_budgets(budgets)
    if isinstance(endpoints, (str, bytes, Mapping)) or not isinstance(endpoints, Iterable):
        raise TypeError("endpoints must be an iterable of mappings")

    planned: dict[tuple[str, str], EndpointTimeout] = {}
    for index, endpoint in enumerate(endpoints):
        item = _plan_endpoint(endpoint, index, table)
        key = (item.path, item.method)
        if key in planned:
            raise ValueError(f"duplicate route {item.route!r}")
        planned[key] = item

    return TimeoutPlan(
        endpoints=tuple(planned[key] for key in sorted(planned)),
        class_budgets_ms=tuple(sorted(table.items())),
    )


def render_sql(plan: TimeoutPlan) -> str:
    """Render ``plan`` as a SQL script, one ``SET LOCAL`` per endpoint."""
    lines = [
        "-- Per-endpoint statement_timeout budgets, generated by repo-ready.",
        f"-- {SIGNATURE}",
    ]
    for endpoint in plan.endpoints:
        source = "override" if endpoint.overridden else endpoint.latency_class
        lines.append("")
        lines.append(f"-- {endpoint.route} ({source})")
        lines.extend(f"-- warning: {warning}" for warning in endpoint.warnings)
        lines.append(endpoint.statement)
    return "\n".join(lines) + "\n"


def _merge_budgets(budgets: Mapping[str, int] | None) -> dict[str, int]:
    table = dict(DEFAULT_CLASS_BUDGETS_MS)
    if budgets is None:
        return table
    if not isinstance(budgets, Mapping):
        raise TypeError("budgets must be a mapping of latency class to milliseconds")
    for name, value in budgets.items():
        table[_class_name(name)] = _check_budget(value, f"budget for class {name!r}")
    return table


def _plan_endpoint(endpoint: Any, index: int, table: Mapping[str, int]) -> EndpointTimeout:
    if not isinstance(endpoint, Mapping):
        raise TypeError(f"endpoint #{index} must be a mapping, got {type(endpoint).__name__}")
    for field in ("route", "latency_class"):
        if field not in endpoint:
            raise ValueError(f"endpoint #{index} is missing {field!r}")

    method, path = parse_route(endpoint["route"])
    latency_class = _class_name(endpoint["latency_class"])
    if latency_class not in table:
        known = ", ".join(sorted(table))
        raise ValueError(f"unknown latency class {latency_class!r} for {method} {path}; known: {known}")

    override = endpoint.get("timeout_ms")
    if override is None:
        timeout_ms = table[latency_class]
    else:
        timeout_ms = _check_budget(override, f"timeout_ms for {method} {path}")

    observed = endpoint.get("observed_p99_ms")
    warnings: list[str] = []
    if observed is not None:
        observed = _check_non_negative(observed, f"observed_p99_ms for {method} {path}")
        if observed >= timeout_ms:
            warnings.append(
                f"observed p99 {observed}ms meets or exceeds the {timeout_ms}ms budget"
            )

    return EndpointTimeout(
        method=method,
        path=path,
        latency_class=latency_class,
        timeout_ms=timeout_ms,
        overridden=override is not None,
        observed_p99_ms=observed,
        warnings=tuple(warnings),
    )


def _class_name(name: Any) -> str:
    if not isinstance(name, str):
        raise TypeError(f"latency class must be a string, got {type(name).__name__}")
    cleaned = name.strip().lower()
    if not cleaned:
        raise ValueError("latency class must not be empty")
    return cleaned


def _check_int(value: Any, label: str) -> int:
    # bool is an int subclass, but True is never a meaningful duration.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer number of milliseconds")
    return value


def _check_budget(value: Any, label: str) -> int:
    value = _check_int(value, label)
    if not MIN_TIMEOUT_MS <= value <= MAX_TIMEOUT_MS:
        raise ValueError(f"{label} must be between {MIN_TIMEOUT_MS} and {MAX_TIMEOUT_MS} ms, got {value}")
    return value


def _check_non_negative(value: Any, label: str) -> int:
    value = _check_int(value, label)
    if value < 0:
        raise ValueError(f"{label} must not be negative, got {value}")
    return value

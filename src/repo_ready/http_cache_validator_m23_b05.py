"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are case-insensitive;
delta-seconds arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers, optionally quoted.  Malformed arguments never
raise: the directive name is recorded in ``CacheControl.invalid`` and its value
stays ``None``.  Only the first occurrence of a repeated directive is used.

``evaluate`` combines both headers with the timing of an exchange and picks
one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response in a shared cache;
- ``revalidate``: the response requires validation (``no-cache``, stale
  outside any stale-while-revalidate window, ``must-revalidate``) or the
  request refuses the cached copy (``no-cache``, ``max-age`` exceeded);
- ``serve_stale``: the response is stale but still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh and may be used as is.

Per RFC 9111 section 4.2.1, a response whose governing freshness directive is
malformed is treated as stale.  No heuristic freshness is applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "evaluate",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are capped there.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``invalid`` lists the names of directives whose argument was malformed,
    in header order and without duplicates.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate`, with the reasons behind the action."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return the delta-seconds value of ``raw``, or ``None`` if malformed."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            value = _parse_delta_seconds(argument if sep else None)
            if value is None:
                invalid.append(name)
            else:
                deltas[name] = value
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (private="Set-Cookie") apply in full.
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header; malformed or negative values yield ``None``."""
    return _parse_delta_seconds(header)


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; otherwise
    ``Expires - Date`` is used when both are given.  A malformed governing
    directive makes the response stale (lifetime ``0``).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def evaluate(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a response.

    Times are seconds on a common clock (e.g. Unix epoch).  ``age_header`` is
    the raw ``Age`` header value; a malformed one is ignored.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = compute_freshness_lifetime(
        response, shared=shared, date=date, expires=expires
    )
    current_age = compute_current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=parse_age(age_header),
    )
    reasons = [f"malformed response directive: {name}" for name in response.invalid]
    reasons += [f"malformed request directive: {name}" for name in request.invalid]

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, (*reasons, reason))

    if response.no_store:
        return decide(BYPASS, "response no-store")
    if request.no_store:
        return decide(BYPASS, "request no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache")

    if current_age < lifetime:
        if request.no_cache and not response.immutable:
            return decide(REVALIDATE, "request no-cache")
        if request.max_age is not None and current_age > request.max_age:
            return decide(REVALIDATE, "current age exceeds request max-age")
        return decide(STORE_FRESH, "response is fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    if must_revalidate:
        return decide(REVALIDATE, "stale and revalidation is required")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache")
    staleness = current_age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        if request.max_age is None or current_age <= request.max_age:
            return decide(SERVE_STALE, "within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")

"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and delta-seconds values
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers, optionally quoted. Malformed values (negative, fractional, empty or
non-numeric) are never raised as errors: the directive is ignored and its name
is recorded in :attr:`CacheControl.malformed`.

``compute_current_age`` implements the age calculation of RFC 9111 §4.2.3 and
``freshness_lifetime`` the lifetime selection of §4.2.1 (``s-maxage`` overrides
``max-age`` in shared caches; no heuristic freshness is applied). ``decide``
folds both into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache`` on either side, a fresh response older than
  the request ``max-age``, or a stale response outside its
  ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response within its ``stale-while-revalidate``
  window (serve it while revalidating in the background);
- ``store_fresh``: a fresh response that may be served from the cache.

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated
conservatively, as if unqualified. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: values above the largest representable integer are clamped
# to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "immutable", "private", "public"})


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reasons: tuple[str, ...]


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
    """Return the delta-seconds in ``raw``, or ``None`` when it is malformed."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; unknown directives are ignored."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            value = _parse_delta_seconds(raw_value if sep else None)
            if value is None:
                malformed.append(name)
            else:
                deltas[name] = value
        elif name in _FLAG_DIRECTIVES:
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
        malformed=tuple(malformed),
    )


def parse_age(header: str | None) -> int:
    """Parse an ``Age`` header; invalid values are ignored as 0 (RFC 9111 §5.1)."""
    first = (header or "").split(",", 1)[0].strip()
    if not _DELTA_SECONDS_RE.fullmatch(first):
        return 0
    return min(int(first), MAX_DELTA_SECONDS)


def compute_current_age(
    *,
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Current age of a stored response per RFC 9111 §4.2.3.

    Times are seconds since the epoch. Negative delays and resident times
    caused by clock skew are clamped to zero.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime per RFC 9111 §4.2.1; 0 when none is given."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def decide(
    response_cache_control: str | None,
    current_age: float,
    *,
    shared: bool,
    request_cache_control: str | None = None,
) -> CacheDecision:
    """Decide how a ``shared`` or private cache handles a stored response."""
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reasons)

    if response.no_store or request.no_store:
        side = "response" if response.no_store else "request"
        return result(BYPASS, f"{side} has no-store")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response has no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request has no-cache")

    if current_age < lifetime:
        if (
            request.max_age is not None
            and current_age > request.max_age
            and not response.immutable
        ):
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and current_age < lifetime + swr:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")

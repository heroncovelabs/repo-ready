"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` field
values into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted values are unquoted, and commas inside quoted
strings do not split directives.  Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
recorded in :attr:`CacheControl.malformed` instead of raising.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3, and ``decide`` folds them into one of four actions:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the stored response
  exceeds, or a stale response outside its stale-while-revalidate window;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: stale, but within ``stale-while-revalidate``.

Only the Python standard library is used and every decision is a pure
function of its inputs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are capped there.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds directives are ``None`` when absent or malformed; the
    names of malformed directives are listed in ``malformed``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not 1*DIGIT."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value, or several field lines.

    The first occurrence of a repeated directive wins (RFC 9111 4.2.1).
    Unknown directives are ignored.
    """
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)

    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, sep, raw = directive.partition("=")
            name = name.strip().lower()
            value = raw.strip() if sep else None
            if value is not None and len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            if name in _DELTA_DIRECTIVES:
                if name in deltas or name in malformed:
                    continue
                seconds = _parse_delta_seconds(value)
                if seconds is None:
                    malformed.append(name)
                else:
                    deltas[name] = seconds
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


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``.  A malformed governing directive makes the response stale
    (lifetime 0), as does the absence of any lifetime directive.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  A missing or malformed ``Age`` field
    value counts as 0.
    """
    age_value = _parse_delta_seconds(age_header.strip() if age_header else None) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = lifetime > age

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return verdict(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache and not (fresh and response.immutable):
        return verdict(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")

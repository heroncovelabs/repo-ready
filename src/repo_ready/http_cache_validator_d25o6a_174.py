"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; unknown directives are ignored. Delta-seconds values that
are negative, non-integer or missing are rejected: the directive is treated as
absent and the problem is recorded in :attr:`CacheControl.errors`, so a
malformed ``max-age`` leaves the response without explicit freshness (and
therefore stale, as RFC 9111 section 4.2.1 recommends) instead of crashing.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide_cache_action`` combines them into one of four deterministic
actions for a shared or private cache:

- ``bypass``: the response must not be stored or served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``;
- ``store_fresh``: the response is fresh and may be served as is.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = ()


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer of seconds, or ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    fields: dict[str, int | bool] = {}
    errors: list[str] = []
    for part in (header or "").split(","):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                errors.append(f"invalid {name} value: {raw_value.strip()!r}")
            elif _DELTA_DIRECTIVES[name] not in fields:
                # The first occurrence of a duplicated directive wins.
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, errors=tuple(errors))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches only. Without an
    explicit lifetime the response is treated as already stale (0 seconds).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps. A missing ``Date`` falls back to
    ``response_time``; a malformed ``Age`` header is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: CacheControl,
    age: int,
    *,
    shared: bool,
    request: CacheControl | None = None,
) -> str:
    """Return the cache action for a stored response of the given ``age``."""
    request = request or CacheControl()
    if response.no_store or request.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        # An immutable fresh response ignores client-forced revalidation.
        if response.immutable:
            return STORE_FRESH
        if request.no_cache:
            return REVALIDATE
        if request.max_age is not None and age > request.max_age:
            return REVALIDATE
        return STORE_FRESH

    if request.no_cache:
        return REVALIDATE
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE

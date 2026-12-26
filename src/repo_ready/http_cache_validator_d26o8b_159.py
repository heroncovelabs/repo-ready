"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` record.  Directive names are case-insensitive, quoted
arguments are accepted, the first occurrence of a repeated directive wins and
unknown directives are ignored.  Age directives whose argument is missing,
negative or not an integer are never raised as errors; they are listed in
``CacheControl.malformed`` and the response is treated as stale (RFC 9111
section 4.2.1).

``current_age`` and ``freshness_lifetime`` follow RFC 9111 sections 4.2.3 and
4.2.1, and ``decide_cache_action`` combines them into one of four
deterministic actions for a shared or private cache:

* ``store_fresh`` - the stored response is fresh and may be served as is.
* ``revalidate`` - the response must be validated with the origin first.
* ``serve_stale`` - the stale response may be served while it is revalidated
  in the background (RFC 5861 ``stale-while-revalidate``).
* ``bypass`` - the response must not be stored or served from this cache.

Timestamps are plain seconds since the epoch so results never depend on the
wall clock.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are capped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide_cache_action``."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds argument, returning ``None`` when it is invalid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    for item in _split_directives(header or ""):
        name, has_argument, argument = item.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" are treated as the
            # unqualified, more restrictive directive.
            values[_FLAG_DIRECTIVES[name]] = True
        elif name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(argument if has_argument else None)
            if seconds is None:
                if name not in malformed:
                    malformed.append(name)
            else:
                values.setdefault(_DELTA_DIRECTIVES[name], seconds)
    return CacheControl(**values, malformed=tuple(malformed))


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    A missing ``Date`` counts as the receipt time and an invalid ``Age``
    header is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches only; a malformed
    directive that would apply yields a lifetime of zero, i.e. stale.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: float,
    date: float | None = None,
    expires: float | None = None,
    authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache handles a stored response of the given ``age``.

    ``authorization`` tells whether the request carried an ``Authorization``
    header, which keeps responses out of shared caches unless the response
    explicitly allows it (RFC 9111 section 3.5).
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if (
        shared
        and authorization
        and not (response.public or response.must_revalidate or response.s_maxage is not None)
    ):
        return decision(BYPASS, "authorized request in shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    # RFC 9111 section 4.2.4: these directives forbid serving stale responses.
    if response.must_revalidate:
        return decision(REVALIDATE, "stale with must-revalidate")
    if shared and response.s_maxage is not None:
        return decision(REVALIDATE, "stale with s-maxage in shared cache")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    quoted = False
    for char in header:
        if char == '"':
            quoted = not quoted
        if char == "," and not quoted:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]

"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted values are unquoted, and delta-seconds values that
are negative, non-integer or missing are recorded in ``CacheControl.invalid``
and otherwise ignored, so malformed input never raises.  When a directive is
repeated, the first occurrence wins.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3 and
``freshness_lifetime`` the directive-based part of section 4.2.1 (``s-maxage``
overrides ``max-age`` for shared caches).  ``decide`` combines both into one of
four deterministic actions:

* ``bypass``      -- the response must not be stored or served from cache
  (``no-store`` anywhere, or ``private`` in a shared cache);
* ``revalidate``  -- the cached response must be validated with the origin;
* ``serve_stale`` -- stale, but inside the ``stale-while-revalidate`` window;
* ``store_fresh`` -- fresh, and may be stored and served without contact.
"""

from __future__ import annotations

from dataclasses import dataclass

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are clamped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "immutable", "private", "public"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; unknown directives are ignored."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` together with the figures that drove it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            escaped = False
            result.append(char)
        return "".join(result)
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on malformed input."""
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if sep else None
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # ``no-cache="field"`` / ``private="field"`` are treated as the
            # unqualified, more conservative form.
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
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (0 when unknown)."""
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
    age_value: str | int | None = None,
) -> int:
    """Return the current age in whole seconds per RFC 9111 section 4.2.3.

    Times are seconds since the epoch.  ``age_value`` is the ``Age`` header;
    a malformed value is ignored.  A missing ``Date`` is taken to be the
    response time.
    """
    if isinstance(age_value, int):
        age = max(age_value, 0)
    else:
        age = parse_delta_seconds(age_value) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    *,
    age: int,
    shared: bool,
    request_header: str | None = None,
) -> CacheDecision:
    """Choose the cache action for a response of the given current ``age``."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(age, 0)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(ACTION_BYPASS, "no-store")
    if shared and response.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        # RFC 8246: an immutable response is not revalidated while fresh.
        return result(ACTION_STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(ACTION_REVALIDATE, "older than request max-age")
    if fresh:
        return result(ACTION_STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(ACTION_SERVE_STALE, "within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")

"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
unknown directives are ignored and quoted values may contain commas.

Malformed delta-seconds values (negative, non-integer or missing) never raise:
the directive name is recorded in :attr:`CacheControl.malformed` and its value
is taken as ``0``, the most conservative reading. For a response this makes
the freshness information invalid, which RFC 9111 section 4.2.1 says should be
treated as stale.

``decide`` combines the response directives, optional request directives and
the response's current age into one :class:`CacheDecision` whose action is
one of:

- ``bypass``: ``no-store`` on either message, or ``private`` in a shared cache
  (checked first);
- ``store_fresh``: the response is fresh and ``immutable``, or fresh and
  acceptable to the request (no request ``no-cache``, age within request
  ``max-age``);
- ``revalidate``: response ``no-cache`` (which overrides ``immutable``),
  request ``no-cache``, the request ``max-age`` is exceeded, or the response
  is stale outside any ``stale-while-revalidate`` window;
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window.

Only the standard library is used and the result depends on the inputs alone.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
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
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are clamped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take for a stored response."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, has_value, raw = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            if field in values:
                continue  # the first occurrence wins
            raw = raw.strip()
            if len(raw) >= 2 and raw[0] == raw[-1] == '"':
                raw = raw[1:-1]
            seconds = parse_delta_seconds(raw) if has_value else None
            if seconds is None:
                malformed.append(name)
                seconds = 0
            values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(malformed=tuple(malformed), **values)  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds the response stays fresh (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``. Without either directive the lifetime is ``0``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: object = None,
) -> int:
    """Current age of a stored response (RFC 9111 section 4.2.3).

    All times are epoch seconds. ``age_value`` is the ``Age`` header; an
    invalid or missing value is ignored (treated as ``0``) per section 5.1.
    """
    age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response needs no validation")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")

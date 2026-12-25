"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
quoted strings may contain commas, and the first occurrence of a repeated
directive wins.  Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers (RFC 9111 §1.2.2);
a malformed value is dropped and its directive name recorded in
``CacheControl.invalid`` instead of raising.

``freshness_lifetime`` (§4.2.1) and ``current_age`` (§4.2.3) implement the
RFC calculations, and ``decide`` folds them into one of four actions:

- ``bypass``: the response must not be stored or served from this cache;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so serve it and revalidate in the
  background;
- ``revalidate``: the stored response must be validated with the origin.

Only the Python standard library is used and no clock is read, so identical
inputs always yield identical decisions.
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

# RFC 9111 §1.2.2: delta-seconds larger than 2**31 are treated as 2**31.
_MAX_DELTA_SECONDS = 2**31
_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "immutable",
        "must-revalidate",
        "no-cache",
        "no-store",
        "private",
        "proxy-revalidate",
        "public",
    }
)


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if malformed.

    Only ASCII digits are accepted, so negative, fractional, signed and empty
    values are rejected.  Values above ``2**31`` are clamped to ``2**31``.
    """
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header.

    Age directives are ``None`` when absent or malformed; malformed ones are
    also listed in ``invalid`` so callers can treat them conservatively.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that produced it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored.  Field-name arguments of ``no-cache`` and
    ``private`` are accepted but treated as the unqualified directive, which
    is the conservative reading RFC 9111 §5.2.2 permits.
    """
    if not header:
        return CacheControl()
    ages: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _AGE_DIRECTIVES and name not in seen:
            seen.add(name)
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                ages[name] = seconds
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 §4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both prefer
    ``max-age`` over ``Expires - Date`` (epoch seconds).  A malformed
    directive that would otherwise apply makes the response stale (lifetime
    0), as §4.2.1 encourages.  No heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int = 0,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 §4.2.3).

    All times are epoch seconds; ``age_value`` is the parsed ``Age`` header
    (see :func:`parse_delta_seconds`).  A missing ``date`` is taken to be
    ``response_time``.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache handles a stored ``response`` of the given ``age``.

    Rules are checked in order, so ``no-store`` always wins:

    1. ``no-store`` on either side, or ``private`` in a shared cache:
       ``bypass``.
    2. Response ``no-cache``: ``revalidate``.
    3. Request ``no-cache``, or a request ``max-age`` that is malformed or
       exceeded by ``age``: ``revalidate`` -- except that a fresh
       ``immutable`` response ignores request ``no-cache`` (RFC 8246).
    4. Fresh (``age < lifetime``): ``store_fresh``.
    5. Stale with ``must-revalidate`` (or, in a shared cache,
       ``proxy-revalidate`` or ``s-maxage``): ``revalidate``.
    6. Stale by at most ``stale-while-revalidate`` seconds: ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires validation")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return result(REVALIDATE, "stale response must be revalidated")
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")

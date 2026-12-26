"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header -- a string, an iterable of field lines, or ``None`` -- into a
:class:`CacheControl`.  Directive names are matched case-insensitively and
commas inside quoted arguments are respected.  The recognised directives are
``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``no-cache``,
``no-store``, ``must-revalidate``, ``proxy-revalidate``, ``immutable``,
``private`` and ``public``; anything else is ignored.  The qualified forms
``no-cache="field"`` and ``private="field"`` are treated as their unqualified
forms, the conservative reading RFC 9111 permits.

Age directives take a non-negative integer number of seconds (an optional
pair of quotes is accepted).  A negative, fractional, non-numeric or missing
value never raises: the directive is dropped and a message is added to
:attr:`CacheControl.errors`.  Following RFC 9111 section 4.2.1, a response
whose ``max-age`` or ``s-maxage`` is malformed is treated as already stale.
Values beyond 2**31 seconds are clamped to :data:`MAX_DELTA_SECONDS`, and
when a directive repeats, its first occurrence wins.

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3.  :func:`decide` combines them into one of four actions:

``bypass``
    The response must not be stored or reused: either message carries
    ``no-store``, or a shared cache sees a ``private`` response.
``store_fresh``
    The response is fresh and may be served from the cache.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.
``revalidate``
    The cache must validate with the origin before reusing the response.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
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
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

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
    errors: tuple[str, ...] = ()

    def has_error(self, directive: str) -> bool:
        """Return whether ``directive`` appeared with a malformed value."""
        prefix = f"{directive}:"
        return any(error.startswith(prefix) for error in self.errors)


@dataclass(frozen=True)
class CacheDecision:
    """How a cache may use a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)
    fields: dict[str, int | bool] = {}
    errors: list[str] = []
    for line in lines:
        for part in _split_directives(line):
            name, sep, raw = part.partition("=")
            name = name.strip().lower()
            value = raw if sep else None
            if name in _DELTA_DIRECTIVES:
                seconds = _parse_delta_seconds(value)
                if seconds is None:
                    errors.append(f"{name}: invalid delta-seconds {value!r}")
                else:
                    fields.setdefault(name, seconds)
            elif name in _FLAG_DIRECTIVES:
                fields[name] = True
    return CacheControl(
        max_age=fields.get("max-age"),
        s_maxage=fields.get("s-maxage"),
        stale_while_revalidate=fields.get("stale-while-revalidate"),
        no_cache=bool(fields.get("no-cache")),
        no_store=bool(fields.get("no-store")),
        must_revalidate=bool(fields.get("must-revalidate")),
        proxy_revalidate=bool(fields.get("proxy-revalidate")),
        immutable=bool(fields.get("immutable")),
        private=bool(fields.get("private")),
        public=bool(fields.get("public")),
        errors=tuple(errors),
    )


def _as_cache_control(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None, *, shared: bool
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without a usable directive the lifetime is 0, and
    a malformed applicable directive also yields 0 so the response is stale.
    """
    cc = _as_cache_control(response)
    names = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in names:
        if cc.has_error(name):
            return 0
        seconds = cc.s_maxage if name == "s-maxage" else cc.max_age
        if seconds is not None:
            return seconds
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date_value: float | None = None,
    age_value: int | str | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the ``Date``
    header (``response_time`` when absent) and ``age_value`` the ``Age``
    header; a malformed ``Age`` is ignored.
    """
    if isinstance(age_value, int):
        age = age_value if age_value >= 0 else 0
    else:
        age = _parse_delta_seconds(age_value) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl | str | Iterable[str] | None,
    *,
    age: int,
    request: CacheControl | str | Iterable[str] | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide what a shared or private cache may do with a stored response.

    ``age`` is the response's current age (see :func:`current_age`).  Rules
    are checked in a fixed order, so the result is deterministic: ``no-store``
    and shared-cache ``private`` bypass the cache; ``no-cache`` forces
    revalidation; a fresh response is served unless the request's
    ``max-age`` is exceeded (an ``immutable`` fresh response ignores request
    ``no-cache`` and ``max-age``); a stale response is served only inside its
    ``stale-while-revalidate`` window and when no directive forbids serving
    stale content.
    """
    res = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(res, shared=shared)
    age = max(0, age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if res.no_store or req.no_store:
        side = "response" if res.no_store else "request"
        return result(BYPASS, f"{side} no-store forbids caching")
    if shared and res.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if res.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = lifetime > age
    if fresh and res.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if req.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    forbids_stale = res.must_revalidate or (
        shared and (res.proxy_revalidate or res.s_maxage is not None)
    )
    if forbids_stale:
        return result(REVALIDATE, "stale response must be revalidated")
    window = res.stale_while_revalidate
    if window is not None and age <= lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")

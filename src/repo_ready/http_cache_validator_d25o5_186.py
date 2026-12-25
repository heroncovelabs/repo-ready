"""Parse ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861
(``stale-while-revalidate``) / RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header -- a string, an iterable of header lines (joined with commas, as
RFC 9110 allows), or ``None`` -- into a :class:`CacheControl`.  Directive
names are matched case-insensitively, quoted values are unquoted, and unknown
directives are kept in :attr:`CacheControl.extensions`.  When a directive
repeats, the first occurrence wins.

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) take
delta-seconds: one or more ASCII digits.  A missing, negative, fractional or
otherwise non-integer value never raises; the directive is left unset and its
name is listed in :attr:`CacheControl.malformed`.  Values above
:data:`MAX_DELTA_SECONDS` are clamped to it (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide` combines them into one of four
deterministic :data:`ACTIONS`:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on
    the request or response, or ``private`` when the cache is shared.
``revalidate``
    The stored response must be validated with the origin first: response or
    request ``no-cache``, a request ``max-age`` the age exceeds, or a stale
    response that may not be served stale.
``store_fresh``
    The response is fresh and may be stored and served as is.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window;
    serve it while revalidating in the background.  Not allowed when
    ``must-revalidate`` applies, nor for a shared cache when ``s-maxage`` or
    ``proxy-revalidate`` applies (RFC 9111 section 4.2.4).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "AGE_DIRECTIVES",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
MAX_DELTA_SECONDS = 2**31

_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; unset age directives are ``None``."""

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
    malformed: tuple[str, ...] = ()
    extensions: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheDecision:
    """What a cache may do with a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` when it is invalid."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    ages: dict[str, int] = {}
    flags: dict[str, bool] = {}
    malformed: list[str] = []
    extensions: dict[str, str | None] = {}
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = _unquote(raw_value.strip()) if sep else None
        if not name or name in seen:
            continue
        seen.add(name)
        if name in AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                ages[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (``no-cache="Set-Cookie"``) are treated as
            # the unqualified directive, which is the conservative reading.
            flags[_FLAG_DIRECTIVES[name]] = True
        else:
            extensions[name] = value
    return CacheControl(
        **ages, **flags, malformed=tuple(malformed), extensions=extensions
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Invalid freshness information makes the response
    stale (lifetime 0), and so does the absence of any explicit lifetime,
    since no heuristic freshness is applied.
    """
    names = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in names:
        if name in response.malformed:
            return 0
        seconds = getattr(response, name.replace("-", "_"))
        if seconds is not None:
            return seconds
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Return the response's current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  An invalid ``Age`` header is ignored.
    """
    age_value = _parse_delta_seconds(age_header.strip() if age_header else None)
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache may use ``response`` at the given current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result("bypass", "no-store")
    if shared and response.private:
        return result("bypass", "private response in shared cache")
    if response.no_cache:
        return result("revalidate", "response no-cache")

    fresh = age < lifetime
    if not (fresh and response.immutable):
        if request.no_cache:
            return result("revalidate", "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result("revalidate", "request max-age exceeded")
    if fresh:
        return result("store_fresh", "fresh")

    if response.must_revalidate:
        return result("revalidate", "stale with must-revalidate")
    if shared and (response.s_maxage is not None or response.proxy_revalidate):
        return result("revalidate", "stale with shared-cache revalidation")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result("serve_stale", "within stale-while-revalidate")
    return result("revalidate", "stale")

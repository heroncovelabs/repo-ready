"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value into a :class:`CacheControl` record; directive names are matched
case-insensitively.  Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``stale-if-error``) must be non-negative decimal
integers; a malformed or negative argument is ignored and its directive is
recorded in ``CacheControl.malformed`` instead of raising.

:func:`currentAge` computes the current age as the ``Age`` header value plus
the seconds the response has resided in the cache (RFC 9111 section 4.2.3,
simplified: the ``Date``-based apparent age is not computed).  A malformed
``Age`` value counts as ``0``.
:func:`decideCacheAction` combines the request and response directives with
the age and freshness lifetime to pick one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused (``no-store`` on
  either side, or a ``private`` response in a shared cache);
- ``store_fresh``: the stored response is fresh and may be served directly;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``revalidate``: the stored response must be validated before use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "currentAge",
    "decideCacheAction",
    "freshnessLifetime",
    "parseCacheControl",
]

BYPASS = "bypass"
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
#: Possible decision actions.
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate", "proxy-revalidate", "immutable", "public", "private"}
)
_DIGITS_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_TOP_LEVEL_COMMA_RE = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed.  ``malformed``
    lists the raw directive texts that were ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    unknown: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decideCacheAction`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _delta(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is not a plain integer."""
    if value is None or not _DIGITS_RE.fullmatch(value):
        return None
    return int(value)


def _split_directives(value: str) -> list[str]:
    return [part.strip() for part in _TOP_LEVEL_COMMA_RE.split(value) if part.strip()]


def parseCacheControl(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty means no directives.

    Raises :class:`TypeError` when ``value`` is neither ``None`` nor a string.
    Malformed directives never raise; they are listed in ``malformed``.
    """
    if value is not None and not isinstance(value, str):
        raise TypeError(f"Cache-Control value must be a string or None, got {type(value).__name__}")
    if not value:
        return CacheControl()
    fields: dict[str, object] = {}
    unknown: list[str] = []
    malformed: list[str] = []
    for part in _split_directives(value):
        name, has_arg, arg = part.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if not _TOKEN_RE.fullmatch(name):
            malformed.append(part)
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = _delta(arg.strip('"') if has_arg else None)
            key = name.replace("-", "_")
            if seconds is None:
                malformed.append(part)
            elif key in fields:
                malformed.append(part)
            else:
                fields[key] = seconds
        elif name in _FLAG_DIRECTIVES:
            if has_arg and name not in ("no-cache", "private"):
                malformed.append(part)
                continue
            if name in ("no-cache", "private") and has_arg and not arg:
                malformed.append(part)
                continue
            fields[name.replace("-", "_")] = True
        else:
            unknown.append(name)
    return CacheControl(
        max_age=fields.get("max_age"),
        s_maxage=fields.get("s_maxage"),
        stale_while_revalidate=fields.get("stale_while_revalidate"),
        stale_if_error=fields.get("stale_if_error"),
        no_cache=bool(fields.get("no_cache", False)),
        no_store=bool(fields.get("no_store", False)),
        no_transform=bool(fields.get("no_transform", False)),
        only_if_cached=bool(fields.get("only_if_cached", False)),
        must_revalidate=bool(fields.get("must_revalidate", False)),
        proxy_revalidate=bool(fields.get("proxy_revalidate", False)),
        immutable=bool(fields.get("immutable", False)),
        public=bool(fields.get("public", False)),
        private=bool(fields.get("private", False)),
        unknown=tuple(unknown),
        malformed=tuple(malformed),
    )


def freshnessLifetime(response: CacheControl, shared: bool) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache uses ``max-age`` only.  Without either, the lifetime is ``0``.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def currentAge(age_header: str | None, resident_seconds: int) -> int:
    """Return the current age: the ``Age`` header value plus time spent in the cache.

    ``age_header`` is the raw ``Age`` header.  A missing, negative, non-integer
    or otherwise malformed value counts as ``0``.  ``resident_seconds`` must be
    a non-negative integer, otherwise :class:`ValueError` is raised.
    """
    if isinstance(resident_seconds, bool) or not isinstance(resident_seconds, int):
        raise TypeError(f"resident_seconds must be an int, got {type(resident_seconds).__name__}")
    if resident_seconds < 0:
        raise ValueError(f"resident_seconds must be non-negative, got {resident_seconds}")
    age = _delta(age_header.strip()) if isinstance(age_header, str) else None
    return (age or 0) + resident_seconds


def decideCacheAction(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: int,
) -> CacheDecision:
    """Decide what a cache does with a stored or incoming response.

    Precedence: ``no-store`` on either side and (for shared caches) ``private``
    force ``bypass``; then ``no-cache`` on either side forces ``revalidate``;
    then a response younger than its lifetime is ``store_fresh``; a stale
    response within ``stale-while-revalidate`` is ``serve_stale``; anything
    else is ``revalidate``.  ``must-revalidate`` (and ``proxy-revalidate`` for
    shared caches) forbids serving stale responses.
    """
    for name, value in (("request", request), ("response", response)):
        if not isinstance(value, CacheControl):
            raise TypeError(f"{name} must be a CacheControl, got {type(value).__name__}")
    if isinstance(current_age, bool) or not isinstance(current_age, int):
        raise TypeError(f"current_age must be an int, got {type(current_age).__name__}")
    if current_age < 0:
        raise ValueError(f"current_age must be non-negative, got {current_age}")
    lifetime = freshnessLifetime(response, shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return result(REVALIDATE, "no-cache")
    if current_age < lifetime:
        return result(STORE_FRESH, "fresh")
    staleness = current_age - lifetime
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and staleness <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    return result(REVALIDATE, "stale")

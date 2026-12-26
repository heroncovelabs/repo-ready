"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control field
value into a :class:`CacheDirectives` record (directive names are matched
case-insensitively), :func:`parse_age` reads an Age field value,
:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111 sections
4.2.1 and 4.2.3, and :func:`decide` maps the directives and timing facts onto
one of the actions in :data:`ACTIONS`.

Malformed delta-seconds (negative, non-integer, empty, or conflicting
duplicates) are ignored and recorded in :attr:`CacheDirectives.malformed`
instead of raising, so a bad header never crashes the caller.  Unknown
directives are ignored as RFC 9111 requires.

Actions
-------
- ``store_fresh``: the stored response is fresh; serve it (and keep it).
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``;
  serve it while a revalidation runs in the background.
- ``revalidate``: the response must be validated with the origin first.
- ``bypass``: the response must not be stored or served from the cache.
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
    "CacheDecision",
    "CacheDirectives",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_RE = re.compile(r"[0-9]+")
_DELTA_NAMES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_NAMES = frozenset(
    {"no-store", "no-transform", "only-if-cached", "must-revalidate", "proxy-revalidate", "immutable", "public"}
)
_FIELD_NAMES = frozenset({"no-cache", "private"})


@dataclass(frozen=True)
class CacheDirectives:
    """Parsed Cache-Control directives.  Absent delta-seconds are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    malformed: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: one of :data:`ACTIONS` plus a short reason."""

    action: str
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings; drop empty items."""
    parts: list[str] = []
    buf: list[str] = []
    quoted = False
    for ch in value:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _field_list(arg: str) -> tuple[str, ...]:
    """Parse a quoted field-name list such as ``"Set-Cookie, Age"``."""
    text = arg.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    names = [item.strip().lower() for item in text.split(",")]
    return tuple(name for name in names if name)


def parse_cache_control(value: str | None) -> CacheDirectives:
    """Parse a Cache-Control field value; ``None`` or empty yields no directives."""
    if value is None:
        return CacheDirectives()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control value must be a string, got {type(value).__name__}")
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    fields: dict[str, tuple[str, ...]] = {}
    malformed: list[str] = []
    for item in _split_directives(value):
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if name in _DELTA_NAMES:
            if not sep or not _DELTA_RE.fullmatch(arg):
                malformed.append(item)
                continue
            seconds = int(arg)
            if name in deltas and deltas[name] != seconds:
                malformed.append(item)
                deltas[name] = None
                continue
            if name not in deltas:
                deltas[name] = seconds
        elif name in _FIELD_NAMES:
            if sep:
                fields[name] = _field_list(arg)
                if name == "private":
                    # A field-qualified private is still a private response; be conservative.
                    flags.add(name)
            else:
                flags.add(name)
        elif name in _FLAG_NAMES:
            if sep:
                malformed.append(item)
            else:
                flags.add(name)
        # Unknown directives are ignored (RFC 9111 section 5.2.3).

    def delta(name: str) -> int | None:
        return deltas.get(name)

    return CacheDirectives(
        max_age=delta("max-age"),
        s_maxage=delta("s-maxage"),
        stale_while_revalidate=delta("stale-while-revalidate"),
        stale_if_error=delta("stale-if-error"),
        no_cache="no-cache" in flags,
        no_cache_fields=fields.get("no-cache", ()),
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        public="public" in flags,
        private="private" in flags,
        private_fields=fields.get("private", ()),
        malformed=tuple(malformed),
    )


def parse_age(value: str | None) -> int | None:
    """Return the Age field as whole seconds, or ``None`` when absent or malformed."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age value must be a string, got {type(value).__name__}")
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return int(text)


def freshness_lifetime(directives: CacheDirectives, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  With neither directive the lifetime is
    ``0``; heuristic and ``Expires`` freshness are not modelled here.
    """
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    return 0


def _non_negative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    return value


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``date`` is the parsed Date header
    (``None`` when absent, treated as no apparent age), ``age`` the parsed Age
    header (``None`` when absent or malformed).  Requires
    ``request_time <= response_time <= now``.
    """
    _non_negative("request_time", request_time)
    _non_negative("response_time", response_time)
    _non_negative("now", now)
    if not request_time <= response_time <= now:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    apparent_age = 0.0 if date is None else max(0.0, response_time - _non_negative("date", date))
    response_delay = response_time - request_time
    corrected_age_value = (0 if age is None else _non_negative("age", age)) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheDirectives,
    *,
    shared: bool,
    age: float,
    request: CacheDirectives | None = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    ``age`` is the current age in seconds (see :func:`current_age`); ``shared``
    selects shared-cache rules.  ``request`` carries the request's Cache-Control
    directives, if any.  Precedence: ``no-store`` (either side) and private
    responses in a shared cache give ``bypass``; then ``no-cache`` gives
    ``revalidate``; then freshness decides between ``store_fresh``,
    ``serve_stale`` (within ``stale-while-revalidate``) and ``revalidate``.
    """
    _non_negative("age", age)
    req = request if request is not None else CacheDirectives()
    if req.no_store:
        return CacheDecision(BYPASS, "request no-store")
    if response.no_store:
        return CacheDecision(BYPASS, "response no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if response.no_cache:
        return CacheDecision(REVALIDATE, "response no-cache")
    if req.no_cache:
        return CacheDecision(REVALIDATE, "request no-cache")
    lifetime = freshness_lifetime(response, shared=shared)
    if req.max_age is not None and age > req.max_age:
        fresh = False
    else:
        fresh = age < lifetime
    if fresh:
        return CacheDecision(STORE_FRESH, "fresh")
    if req.only_if_cached:
        return CacheDecision(BYPASS, "only-if-cached and not fresh")
    must_not_serve_stale = response.must_revalidate or (shared and response.proxy_revalidate)
    overdue = age - lifetime
    if not must_not_serve_stale and response.stale_while_revalidate is not None:
        if overdue <= response.stale_while_revalidate:
            return CacheDecision(SERVE_STALE, "stale within stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")

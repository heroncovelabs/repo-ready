"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for the ``stale-while-revalidate`` and ``immutable`` extensions.

Parsing
-------
:func:`parse_cache_control` turns a ``Cache-Control`` field value (request or
response) into a frozen :class:`CacheControl`.  Directive names are matched
case-insensitively; arguments may use token or quoted-string form, and commas
inside quoted strings (``private="a, b"``) do not split directives.  When a
directive repeats, its first occurrence wins.

``max-age``, ``s-maxage`` and ``stale-while-revalidate`` take delta-seconds: a
non-negative integer, clamped to :data:`MAX_DELTA_SECONDS`.  A missing,
negative or non-integer argument never raises; the directive is left unset and
its name is listed in :attr:`CacheControl.invalid`.  As RFC 9111 section 4.2.1
encourages, a response whose freshness directive is invalid is treated as
stale.

Decisions
---------
:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111 sections
4.2.1 and 4.2.3.  :func:`decide_cache_action` combines them into a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`, checked in
this order:

1. ``bypass``: ``no-store`` on the request or response, or a ``private``
   response seen by a shared cache;
2. ``revalidate``: ``no-cache`` on the response, or ``no-cache`` / an exceeded
   ``max-age`` on the request (ignored for a fresh ``immutable`` response);
3. ``store_fresh``: the response is still fresh;
4. ``serve_stale``: stale, but within its ``stale-while-revalidate`` window;
5. ``revalidate``: otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Possible values of :attr:`CacheDecision.action`.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Upper bound for delta-seconds values (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; unset deltas are ``None``."""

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
    """The outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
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
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` or ``""`` gives defaults."""
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    invalid: set[str] = set()
    for part in _split_directives(header):
        name, has_value, raw = part.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw)) if has_value else None
            if seconds is None:
                invalid.add(name)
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
        invalid=tuple(sorted(invalid)),
    )


def _coerce(cache_control: CacheControl | str | None) -> CacheControl:
    if isinstance(cache_control, CacheControl):
        return cache_control
    return parse_cache_control(cache_control)


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both prefer
    ``Expires - Date`` when ``date`` and ``expires`` (epoch seconds) are given.
    An invalid freshness directive, or no freshness information, gives ``0``.
    """
    cc = _coerce(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  A malformed ``Age`` value is ignored, as RFC
    9111 section 5.1 requires; for a list, only the first member is used.
    """
    if isinstance(age_header, str):
        age_header = age_header.split(",", 1)[0]
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    shared: bool,
    age: int,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given ``age``.

    ``response`` and ``request`` are ``Cache-Control`` values or parsed
    :class:`CacheControl` objects.  ``shared`` selects shared-cache rules
    (``s-maxage``, ``private``).  See the module docstring for the order in
    which rules apply.
    """
    res = _coerce(response)
    req = _coerce(request)
    age = max(0, age)
    lifetime = freshness_lifetime(res, shared=shared, date=date, expires=expires)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if res.no_store or req.no_store:
        return decision("bypass", "no-store directive present")
    if shared and res.private:
        return decision("bypass", "private response in a shared cache")
    if res.no_cache:
        return decision("revalidate", "response no-cache requires revalidation")
    fresh = age < lifetime
    if not (fresh and res.immutable):
        if req.no_cache:
            return decision("revalidate", "request no-cache requires revalidation")
        if req.max_age is not None and age > req.max_age:
            return decision("revalidate", "older than request max-age")
    if fresh:
        return decision("store_fresh", "response is fresh")
    swr = res.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return decision("serve_stale", "within stale-while-revalidate window")
    return decision("revalidate", "response is stale")

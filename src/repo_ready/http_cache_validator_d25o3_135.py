"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 8246
(``immutable``).

Parsing
-------
:func:`parse_cache_control` turns a ``Cache-Control`` field value (a string,
several field lines, or ``None``) into a :class:`CacheControl`.  Directive
names are matched case-insensitively and values may be quoted.  Recognised
directives are ``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``no-cache``, ``no-store``, ``must-revalidate``, ``proxy-revalidate``,
``private``, ``public`` and ``immutable``; others are ignored.  When a
directive repeats, the first occurrence wins.

Age directives take delta-seconds: a non-negative decimal integer.  A missing,
negative, fractional or otherwise non-numeric value never raises; the
directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Values beyond 2**31 are capped at 2**31
(RFC 9111 section 1.2.2).

Decisions
---------
:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them with the request and
response directives into a :class:`CacheDecision` whose ``action`` is one of
:data:`ACTIONS`, checked in this order:

1. ``bypass``: ``no-store`` on the request or response, or an unqualified
   ``private`` response in a shared cache.  ``no-store`` wins over every other
   directive.
2. ``revalidate``: an unqualified ``no-cache`` response, or a request
   ``no-cache`` / ``max-age`` the stored response does not satisfy.  A fresh
   ``immutable`` response ignores the request directives (RFC 8246 reload).
3. ``store_fresh``: the response is fresh.
4. ``serve_stale``: the response is stale by no more than its
   ``stale-while-revalidate`` window and ``must-revalidate`` (or, in a shared
   cache, ``proxy-revalidate``) is absent; the caller should revalidate in the
   background.
5. ``revalidate``: otherwise.

A malformed ``max-age`` or (shared caches only) ``s-maxage`` makes the
response stale, as RFC 9111 section 4.2.1 requires for invalid freshness
information.
"""

from __future__ import annotations

import re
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
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
#: Every action :func:`decide` can return.
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value kept; larger values are capped (RFC 9111 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-store", "must-revalidate", "proxy-revalidate", "public", "immutable"})
_FIELD_LIST_DIRECTIVES = frozenset({"no-cache", "private"})
_DIRECTIVE_RE = re.compile(
    r'\s*([!#$%&\'*+\-.^_`|~0-9A-Za-z]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,\s]*))?\s*(?:,|$)'
)
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``no_cache`` and ``private`` are ``True`` only for the unqualified forms;
    field names given as ``no-cache="..."`` or ``private="..."`` are kept,
    lower-cased, in ``no_cache_fields`` and ``private_fields``.  ``invalid``
    lists age directives whose value was malformed, in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    immutable: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`; ages and lifetimes are in seconds."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int

    @property
    def is_fresh(self) -> bool:
        """Return ``True`` when the response is younger than its lifetime."""
        return self.current_age < self.freshness_lifetime


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _directives(header: str) -> Iterable[tuple[str, str | None]]:
    position = 0
    while position < len(header):
        match = _DIRECTIVE_RE.match(header, position)
        if match is None:
            # Skip an unparseable fragment up to the next comma.
            comma = header.find(",", position)
            position = len(header) if comma == -1 else comma + 1
            continue
        position = match.end()
        yield match.group(1).lower(), match.group(2)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values; never raises on bad input."""
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)
    seen: set[str] = set()
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for name, raw in _directives(text):
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw)
            if seconds is None:
                invalid.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
        elif name in _FIELD_LIST_DIRECTIVES:
            attribute = name.replace("-", "_")
            names = tuple(part.strip().lower() for part in _unquote(raw or "").split(",") if part.strip())
            if names:
                fields[f"{attribute}_fields"] = names
            else:
                fields[attribute] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in whole seconds.

    Uses ``s-maxage`` (shared caches only), then ``max-age``, then
    ``expires - date`` (epoch seconds); without any of them the lifetime is 0.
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
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Return the stored response's current age in whole seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  A malformed ``Age`` header is ignored; for a
    list-valued header the first member is used (RFC 9111 section 5.1).
    """
    age_value = 0
    if age_header is not None:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    *,
    age: int,
    request: CacheControl | None = None,
    shared: bool = False,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given ``age``.

    See the module docstring for the order in which rules apply.
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = max(0, age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if not (fresh and response.immutable):
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")

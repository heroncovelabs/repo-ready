"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively.  Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) may be wrapped in double quotes.  Values above
``2**31`` are clamped to ``2**31``.  A delta-seconds directive that is missing
its value, negative, or contains anything other than the digits ``0``-``9`` is
*malformed*: it is recorded in :attr:`CacheControl.malformed` and never raises.

``decide`` chooses one of four actions for a cache entry:

* ``bypass`` - the response must not be stored or served from the cache
  (``no-store`` in either direction, or ``private`` in a shared cache).
* ``revalidate`` - the origin must be contacted before the response is used
  (``no-cache``, stale without a usable stale-while-revalidate window, or a
  request ``max-age`` the current age exceeds).
* ``serve_stale`` - the response is stale but still within its
  ``stale-while-revalidate`` window.
* ``store_fresh`` - the response is storable and fresh.

Freshness lifetime comes from ``max-age``, or from ``s-maxage`` in a shared
cache.  In a shared cache a malformed ``s-maxage`` yields a lifetime of 0 and
does not fall back to ``max-age``.  A private cache ignores ``s-maxage``
entirely.  A malformed ``max-age`` yields a lifetime of 0.  A response with
neither directive has a lifetime of 0; heuristic and ``Expires`` freshness are
out of scope.  ``immutable`` and ``public`` are parsed and exposed but do not
change decisions.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "private", "public", "immutable"})
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when the directive is absent or
    malformed; ``malformed`` lists the names of malformed directives.
    ``no_cache`` and ``private`` are true whether or not a field-name argument
    was given.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`, with the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a delta-seconds value clamped to ``2**31``, or ``None`` if malformed.

    The value may be wrapped in double quotes and surrounded by optional
    whitespace.  ``None``, empty strings, negative numbers, decimals, and any
    non-ASCII-digit content are malformed.  This function never raises.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Avoid int() on huge strings (Python limits int string conversion length).
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  ``None`` or empty yields defaults."""
    if not header:
        return CacheControl()

    values: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: set[str] = set()

    for token in _split_directives(header):
        name, sep, arg = token.partition("=")
        name = name.strip().lower()
        arg = arg.strip() if sep else None

        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(arg) if arg is not None else None
            if parsed is None:
                malformed.add(name)
                continue
            if name in values and values[name] != parsed:
                # Conflicting duplicates are treated as malformed.
                malformed.add(name)
                values[name] = None
                continue
            if name in malformed:
                continue
            values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    def _value(name: str) -> int | None:
        if name in malformed:
            return None
        return values.get(name)

    return CacheControl(
        max_age=_value("max-age"),
        s_maxage=_value("s-maxage"),
        stale_while_revalidate=_value("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a parsed response.

    In a shared cache a valid ``s-maxage`` overrides ``max-age``, and a
    malformed ``s-maxage`` gives 0 without falling back to ``max-age``.  A
    private cache ignores ``s-maxage``.  A malformed ``max-age`` gives 0.
    """
    if shared and "s-maxage" in cc.malformed:
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(age_header: str | None, response_time: float, now: float) -> int:
    """Return the current age in whole seconds.

    The ``Age`` header value is added to the time the response has spent in
    the cache, ``now - response_time``, clamped at zero.  A malformed ``Age``
    header is treated conservatively as ``2**31``, which makes the response
    stale.
    """
    if age_header is None or age_header.strip() == "":
        initial = 0
    else:
        parsed = parse_delta_seconds(age_header)
        initial = MAX_DELTA_SECONDS if parsed is None else parsed
    resident = max(0, int(now - response_time))
    return initial + resident


def decide(
    request_cache_control: str | None,
    response_cache_control: str | None,
    *,
    age_header: str | None = None,
    response_time: float = 0,
    now: float = 0,
    shared: bool = True,
) -> CacheDecision:
    """Choose the cache action for a stored response and an incoming request."""
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(age_header, response_time, now)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if req.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")

    if "max-age" in req.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(ACTION_REVALIDATE, "age exceeds request max-age")

    if age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")

    swr = 0 if "stale-while-revalidate" in resp.malformed else (resp.stale_while_revalidate or 0)
    if age - lifetime < swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")

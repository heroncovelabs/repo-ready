"""Parse HTTP ``Cache-Control`` directives and decide how a cache should act.

Pure standard library, following RFC 9111.  :func:`parseCacheControl` turns a
header value into a :class:`CacheControl` record; directive names are matched
case-insensitively and malformed delta-second arguments (negative, non-integer
or empty) are ignored and recorded in ``invalid`` instead of raising.

:func:`freshnessLifetime` gives the lifetime of a stored response for a shared
or a private cache, :func:`currentAge` implements the age calculation of RFC
9111 section 4.2.3 and :func:`decideCacheAction` returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`:

- ``store_fresh``: store the response and serve it, it is still fresh;
- ``serve_stale``: serve the stale response while revalidating in the
  background, allowed by ``stale-while-revalidate``;
- ``revalidate``: the cache must contact the origin before serving;
- ``bypass``: do not store or serve from the cache at all.

Precedence: ``no-store`` on either side bypasses the cache first; in a shared
cache a ``private`` response is bypassed next; ``no-cache`` forces revalidation
before any freshness check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "currentAge",
    "decideCacheAction",
    "freshnessLifetime",
    "parseAge",
    "parseCacheControl",
]

#: Cache actions, from most to least permissive.
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_SECONDS_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"})
_FIELD_LIST_DIRECTIVES = frozenset({"private", "no-cache"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate", "proxy-revalidate",
     "public", "private", "immutable", "must-understand"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-second fields are ``None`` when absent or invalid.  ``flags`` holds
    the lower-cased names of argument-less directives; ``invalid`` lists the
    ``name=value`` pairs that were ignored as malformed.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    flags: frozenset[str] = frozenset()
    invalid: tuple[str, ...] = ()

    @property
    def no_store(self) -> bool:
        return "no-store" in self.flags

    @property
    def no_cache(self) -> bool:
        return "no-cache" in self.flags

    @property
    def private(self) -> bool:
        return "private" in self.flags

    @property
    def public(self) -> bool:
        return "public" in self.flags

    @property
    def immutable(self) -> bool:
        return "immutable" in self.flags

    @property
    def must_revalidate(self) -> bool:
        return "must-revalidate" in self.flags or "proxy-revalidate" in self.flags


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decideCacheAction`.

    ``freshness_lifetime`` and ``age`` are the values used for the decision,
    in seconds.  ``reason`` is a short stable identifier for the rule applied.
    """

    action: str
    reason: str
    freshness_lifetime: int
    age: float


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
        if escaped:
            current.append(char)
            escaped = False
        elif in_quotes and char == "\\":
            current.append(char)
            escaped = True
        elif char == '"':
            current.append(char)
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return text


def parseAge(value: object) -> int | None:
    """Return ``value`` as a non-negative integer, or ``None`` when malformed.

    Accepts ASCII digits only, optionally surrounded by whitespace or quotes.
    Negative numbers, decimals, signs, empty text and non-strings give ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    text = _unquote(value.strip())
    if not text or not all("0" <= char <= "9" for char in text):
        return None
    return int(text)


def parseCacheControl(value: object) -> CacheControl:
    """Parse a ``Cache-Control`` header value; directive names are case-insensitive.

    ``None`` or an empty string yields an empty :class:`CacheControl`.  Non-string
    input raises :class:`TypeError`.  Malformed delta-second arguments are never
    fatal: they are dropped and reported in ``invalid``.  A delta-second directive
    that appears several times with different values is treated as malformed.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string, got {type(value).__name__}")
    numbers: dict[str, int] = {}
    conflicting: set[str] = set()
    invalid: list[str] = []
    flags: set[str] = set()
    for raw in _split_directives(value):
        item = raw.strip()
        if not item:
            continue
        name, has_arg, arg = item.partition("=")[0].strip().lower(), "=" in item, item.partition("=")[2]
        if not name:
            invalid.append(item)
            continue
        if name in _DELTA_SECONDS_DIRECTIVES:
            number = parseAge(arg) if has_arg else None
            if number is None:
                invalid.append(f"{name}={arg.strip()}" if has_arg else name)
                continue
            if name in numbers and numbers[name] != number:
                conflicting.add(name)
            numbers.setdefault(name, number)
        elif not has_arg and name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _FIELD_LIST_DIRECTIVES and arg.strip():
            flags.add(name)
        else:
            invalid.append(item)
    for name in conflicting:
        invalid.append(f"{name} (conflicting values)")
        numbers.pop(name, None)
    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        flags=frozenset(flags),
        invalid=tuple(sorted(invalid)),
    )


def _as_control(value: object) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    if value is None or isinstance(value, str):
        return parseCacheControl(value)
    raise TypeError(f"expected CacheControl, str or None, got {type(value).__name__}")


def _seconds(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value < 0 or value == float("inf"):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def freshnessLifetime(response: CacheControl | str | None, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds of a response.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  With neither directive the lifetime is
    ``0``: the response is stale at once.  ``Expires`` is not consulted.
    """
    control = _as_control(response)
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    return 0


def currentAge(
    *,
    date: float,
    age_header: object,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age of a response in seconds (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` header as a Unix timestamp, ``age_header``
    the ``Age`` header (``None`` or malformed values count as ``0``), and the
    three times are the request start, response arrival and current time.
    ``request_time`` must not be after ``response_time``, and ``response_time``
    must not be after ``now``.
    """
    date_value = _seconds("date", date)
    request_at = _seconds("request_time", request_time)
    response_at = _seconds("response_time", response_time)
    now_at = _seconds("now", now)
    if request_at > response_at:
        raise ValueError("request_time must not be after response_time")
    if response_at > now_at:
        raise ValueError("response_time must not be after now")
    age_value = parseAge(age_header) or 0
    apparent_age = max(0.0, response_at - date_value)
    corrected_age_value = age_value + (response_at - request_at)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now_at - response_at
    return corrected_initial_age + resident_time


def decideCacheAction(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    shared: bool,
    age: float,
) -> CacheDecision:
    """Decide what a cache does with a response it holds, or is about to store.

    Rules, in order:

    1. ``no-store`` on the request or the response: ``bypass`` (``no-store``).
    2. ``private`` response in a shared cache: ``bypass`` (``private``).
    3. ``no-cache`` on the response: ``revalidate`` (``no-cache``).
    4. ``no-cache`` on the request: ``revalidate`` (``request-no-cache``).
    5. ``age`` below the freshness lifetime: ``store_fresh`` (``fresh``).
    6. Stale, but within ``stale-while-revalidate`` of the lifetime and not
       ``must-revalidate``: ``serve_stale`` (``stale-while-revalidate``).
    7. Otherwise ``revalidate`` (``stale``).
    """
    req = _as_control(request)
    resp = _as_control(response)
    current = _seconds("age", age)
    lifetime = freshnessLifetime(resp, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current)

    if req.no_store or resp.no_store:
        return decision(BYPASS, "no-store")
    if shared and resp.private:
        return decision(BYPASS, "private")
    if resp.no_cache:
        return decision(REVALIDATE, "no-cache")
    if req.no_cache:
        return decision(REVALIDATE, "request-no-cache")
    if current < lifetime:
        return decision(STORE_FRESH, "fresh")
    window = resp.stale_while_revalidate or 0
    if window and not resp.must_revalidate and current - lifetime < window:
        return decision(SERVE_STALE, "stale-while-revalidate")
    return decision(REVALIDATE, "stale")

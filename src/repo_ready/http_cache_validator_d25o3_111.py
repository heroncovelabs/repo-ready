"""Parse ``Cache-Control`` directives and decide how a cache should act (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value into a frozen :class:`CacheDirectives` record.  Directive names
are case-insensitive.  Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``stale-if-error``) must be a run of ASCII digits;
negative, signed, fractional or otherwise malformed values are dropped (left
as ``None``) and described in :attr:`CacheDirectives.malformed`, so a bad
directive never raises.  Values above 2147483648 are clamped to that bound, as
RFC 9111 section 1.2.2 allows.  Unknown directives are ignored.

:func:`parse_age` reads an ``Age`` header (``None`` when absent or malformed),
:func:`freshness_lifetime` picks the lifetime for a shared or private cache,
:func:`current_age` applies the corrected-age arithmetic of RFC 9111 section
4.2.3, and :func:`decide` maps the response and request directives onto one of
the actions in :data:`ACTIONS`:

- ``bypass``: do not store or serve from cache (``no-store``, or ``private``
  in a shared cache);
- ``store_fresh``: the response is fresh, store it and serve it;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, serve it while revalidating;
- ``revalidate``: the response must be validated with the origin first.

Times are whole seconds (ints).  Every function validates its inputs and
raises :class:`TypeError` for wrong types and :class:`ValueError` for negative
or inconsistent values.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "DELTA_SECONDS_MAX",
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

#: Actions returned by :func:`decide`.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Upper bound for delta-seconds values (RFC 9111 section 1.2.2).
DELTA_SECONDS_MAX = 2147483648

_DELTA_FIELDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
}
_FLAG_FIELDS = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "no-transform": "no_transform",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "only-if-cached": "only_if_cached",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
#: Flags that accept a field-name argument (``no-cache="Set-Cookie"``).
_ARGUMENT_FLAGS = frozenset({"no-cache", "private"})
_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheDirectives:
    """Parsed ``Cache-Control`` directives; absent delta-seconds are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: the ``action`` (one of :data:`ACTIONS`) and why."""

    action: str
    reason: str


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    quoted = False
    escaped = False
    for char in text:
        if quoted:
            buf.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            buf.append(char)
        elif char == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(char)
    parts.append("".join(buf))
    return parts


def _parse_delta(raw: str) -> int | None:
    """Return the clamped delta-seconds value, or ``None`` if not digits only."""
    if not raw or not all(char in _DIGITS for char in raw):
        return None
    return min(int(raw), DELTA_SECONDS_MAX)


def parse_cache_control(value: str | None) -> CacheDirectives:
    """Parse a ``Cache-Control`` header value; ``None`` or blank gives no directives.

    Raises :class:`TypeError` when ``value`` is neither a string nor ``None``.
    Malformed directives never raise; they are listed in ``malformed``.
    """
    if value is None:
        return CacheDirectives()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control value must be a string or None, got {type(value).__name__}")
    fields: dict[str, object] = {}
    malformed: list[str] = []
    for token in _split_directives(value):
        name, has_argument, argument = token.partition("=")
        name = name.strip().lower()
        argument = argument.strip()
        if not name:
            continue
        if name in _DELTA_FIELDS:
            field = _DELTA_FIELDS[name]
            parsed = _parse_delta(argument) if has_argument else None
            if parsed is None:
                malformed.append(f"{name} must be a non-negative integer")
            elif fields.get(field, parsed) != parsed:
                malformed.append(f"{name} given conflicting values")
            else:
                fields[field] = parsed
        elif name in _FLAG_FIELDS:
            if has_argument and name not in _ARGUMENT_FLAGS:
                malformed.append(f"{name} does not take an argument")
            else:
                fields[_FLAG_FIELDS[name]] = True
    return CacheDirectives(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value into whole seconds.

    Returns ``None`` when the header is absent, blank, negative, signed,
    fractional or otherwise not a run of digits.  Values above
    :data:`DELTA_SECONDS_MAX` are clamped to it.  Raises :class:`TypeError`
    for a non-string, non-``None`` value.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age value must be a string or None, got {type(value).__name__}")
    return _parse_delta(value.strip())


def freshness_lifetime(directives: CacheDirectives, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a shared or private cache.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  With neither directive the lifetime is ``0``
    (heuristic freshness and ``Expires`` are not modelled here).
    """
    if not isinstance(directives, CacheDirectives):
        raise TypeError(f"directives must be CacheDirectives, got {type(directives).__name__}")
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    return 0


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def current_age(
    age_header: int | None,
    date_seconds: int,
    response_time: int,
    now: int,
) -> int:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``age_header`` is the parsed ``Age`` value (``None`` when absent or
    malformed), ``date_seconds`` the ``Date`` header as epoch seconds,
    ``response_time`` when the response was received and ``now`` the current
    time.  The apparent age is never negative, so a ``Date`` in the future
    does not reduce the age.  Raises :class:`ValueError` when ``now`` is
    earlier than ``response_time``.
    """
    if age_header is not None:
        _check_seconds("age_header", age_header)
    date_seconds = _check_seconds("date_seconds", date_seconds)
    response_time = _check_seconds("response_time", response_time)
    now = _check_seconds("now", now)
    if now < response_time:
        raise ValueError(f"now ({now}) must not be earlier than response_time ({response_time})")
    apparent_age = max(0, response_time - date_seconds)
    corrected_initial_age = max(apparent_age, age_header or 0)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheDirectives,
    *,
    age: int,
    shared: bool = False,
    request: CacheDirectives | None = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response of the given current ``age``.

    Precedence, first match wins:

    1. ``no-store`` on the request or response, or ``private`` in a shared
       cache: ``bypass``.
    2. ``no-cache`` on the request or response: ``revalidate``.
    3. A request ``max-age`` smaller than ``age``: ``revalidate``.
    4. Fresh (``age`` below the lifetime from :func:`freshness_lifetime`):
       ``store_fresh``.
    5. Stale and ``must-revalidate`` (or ``proxy-revalidate`` in a shared
       cache): ``revalidate``.
    6. Stale within ``stale-while-revalidate`` of the lifetime: ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    if not isinstance(response, CacheDirectives):
        raise TypeError(f"response must be CacheDirectives, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheDirectives):
        raise TypeError(f"request must be CacheDirectives or None, got {type(request).__name__}")
    age = _check_seconds("age", age)
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")

    if (request is not None and request.no_store) or response.no_store:
        return CacheDecision(BYPASS, "no-store forbids storing this response")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response must not be stored by a shared cache")
    if response.no_cache or (request is not None and request.no_cache):
        return CacheDecision(REVALIDATE, "no-cache requires validation before use")
    if request is not None and request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "response is older than the request max-age")

    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "response is fresh")

    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    if must_revalidate:
        return CacheDecision(REVALIDATE, "stale response must be revalidated")
    staleness = age - lifetime
    if response.stale_while_revalidate is not None and staleness <= response.stale_while_revalidate:
        return CacheDecision(SERVE_STALE, "stale within stale-while-revalidate window")
    return CacheDecision(REVALIDATE, "response is stale")

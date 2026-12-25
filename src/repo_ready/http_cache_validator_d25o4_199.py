"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record; :func:`decide` combines a
request directive set, a response directive set and the timing facts
(``age``, ``response_time``, ``request_time``) into a :class:`CacheDecision`
naming one of the :data:`ACTIONS`.

Parsing rules
-------------
- Directive names are matched case-insensitively.
- ``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``max-stale``,
  ``min-fresh`` and ``stale-if-error`` take a non-negative integer.  A value
  that is missing, signed, empty, non-numeric or quoted is *malformed*: the
  directive is ignored (treated as absent) and recorded in
  ``CacheControl.malformed`` instead of raising.  Duplicate delta-seconds
  directives that disagree are also malformed; equal duplicates are accepted.
- Boolean directives (``no-cache``, ``no-store``, ``must-revalidate``,
  ``proxy-revalidate``, ``immutable``, ``private``, ``public``, ``only-if-cached``,
  ``no-transform``, ``must-understand``) take no value.  ``no-cache`` and
  ``private`` may carry a quoted field-name list; the list is recorded but
  the directive still applies to the whole response (RFC 9111 section 5.2.2).
- Unknown directives are ignored.
- Empty elements of the comma list are skipped.
- A malformed header never raises; it only populates ``malformed``.

Decision rules (RFC 9111 section 4)
-----------------------------------
- ``no-store`` on either side forbids storage: action ``bypass``.  It takes
  precedence over every freshness rule.
- ``freshness_lifetime``: a shared cache prefers ``s-maxage`` over
  ``max-age``; a private cache uses ``max-age`` only.  Without either, the
  lifetime is 0.
- ``current_age = age + max(0, response_time - request_time)`` (a simplified
  corrected-age model); negative inputs raise ``ValueError``.
- ``fresh`` while ``current_age < freshness_lifetime``.
- A request with ``no-cache`` or a response with ``no-cache`` requires
  revalidation before use: action ``revalidate``.
- A stale response within ``stale-while-revalidate`` of its staleness
  window is served as ``serve_stale`` (the caller revalidates in the
  background).  Otherwise a stale response requires ``revalidate``.
- A fresh response is ``store_fresh`` (store and serve).
- ``private`` responses are not stored by a shared cache: ``bypass``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Cache actions, in documentation order.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = frozenset(
    {
        "max-age",
        "s-maxage",
        "stale-while-revalidate",
        "stale-if-error",
        "max-stale",
        "min-fresh",
    }
)
_FIELD_LIST_DIRECTIVES = frozenset({"no-cache", "private"})
_BOOLEAN_DIRECTIVES = frozenset(
    {
        "no-store",
        "no-transform",
        "only-if-cached",
        "must-revalidate",
        "proxy-revalidate",
        "must-understand",
        "immutable",
        "public",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds fields are ``None`` when absent or malformed.  ``malformed``
    lists the offending directive texts, in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    must_understand: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    no_cache_fields: tuple[str, ...] = ()
    private_fields: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``action`` is one of :data:`ACTIONS`; ``fresh`` tells whether the response
    was fresh at ``current_age``; ``freshness_lifetime`` and ``current_age``
    are the values used; ``reason`` is a short stable code.
    """

    action: str
    fresh: bool
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta(value: str | None) -> int | None:
    """Return ``value`` as a non-negative int, or ``None`` when malformed."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    return int(value)


def _split_directives(header: str) -> list[str]:
    """Split a comma-separated header, ignoring commas inside quoted strings.

    Empty elements are dropped.  Quoted field lists such as
    ``private="Set-Cookie, X-Foo"`` stay in one element.
    """
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        if char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _field_list(value: str) -> tuple[str, ...]:
    """Return the names in a quoted field-name list (``"a, b"``)."""
    inner = value.strip().strip('"')
    return tuple(name.strip().lower() for name in inner.split(",") if name.strip())


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; malformed parts never raise.

    ``None`` or an empty string yields a default :class:`CacheControl`.
    Raises :class:`TypeError` only when ``header`` is neither ``None`` nor a
    string.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")

    values: dict[str, object] = {}
    malformed: list[str] = []
    for item in _split_directives(header):
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        raw = raw.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            parsed = _parse_delta(raw)
            if parsed is None or (name in values and values[name] != parsed):
                malformed.append(item)
                if name in values and parsed is not None:
                    # Conflicting duplicates: discard the directive entirely.
                    values[name] = None
                continue
            values.setdefault(name, parsed)
        elif name in _FIELD_LIST_DIRECTIVES:
            if sep and raw is not None:
                values[name + "-fields"] = _field_list(raw)
            values[name] = True
        elif name in _BOOLEAN_DIRECTIVES:
            if sep:
                # A boolean directive must not carry a value: malformed.
                malformed.append(item)
            else:
                values[name] = True
        # Unknown directives are ignored (RFC 9111 section 5.2.3).

    def delta(key: str) -> int | None:
        found = values.get(key)
        return found if isinstance(found, int) else None

    return CacheControl(
        max_age=delta("max-age"),
        s_maxage=delta("s-maxage"),
        stale_while_revalidate=delta("stale-while-revalidate"),
        stale_if_error=delta("stale-if-error"),
        max_stale=delta("max-stale"),
        min_fresh=delta("min-fresh"),
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        no_transform=bool(values.get("no-transform")),
        only_if_cached=bool(values.get("only-if-cached")),
        must_revalidate=bool(values.get("must-revalidate")),
        proxy_revalidate=bool(values.get("proxy-revalidate")),
        must_understand=bool(values.get("must-understand")),
        immutable=bool(values.get("immutable")),
        public=bool(values.get("public")),
        private=bool(values.get("private")),
        no_cache_fields=tuple(values.get("no-cache-fields", ())),
        private_fields=tuple(values.get("private-fields", ())),
        malformed=tuple(malformed),
    )


def _check_non_negative(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without a usable directive the lifetime is 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def decide(
    response: CacheControl,
    *,
    request: CacheControl | None = None,
    age: int = 0,
    response_time: int = 0,
    request_time: int = 0,
    shared: bool = True,
) -> CacheDecision:
    """Return the cache action for a response.

    ``age`` is the Age header value; ``response_time`` and ``request_time``
    are the times the response arrived and the request was sent, in the same
    unit.  All of them must be non-negative integers (``ValueError`` /
    ``TypeError`` otherwise).  ``request`` is the parsed request directives;
    ``shared`` selects shared-cache rules.
    """
    _check_non_negative("age", age)
    _check_non_negative("response_time", response_time)
    _check_non_negative("request_time", request_time)
    request = request or CacheControl()

    lifetime = freshness_lifetime(response, shared)
    current_age = age + max(0, response_time - request_time)

    def result(action: str, fresh: bool, reason: str) -> CacheDecision:
        return CacheDecision(action, fresh, lifetime, current_age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, False, "no-store")
    if response.private and shared:
        return result(BYPASS, False, "private-shared")
    if request.no_cache or response.no_cache:
        return result(REVALIDATE, current_age < lifetime, "no-cache")
    if current_age < lifetime:
        return result(STORE_FRESH, True, "fresh")
    staleness = current_age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and staleness <= swr and not response.must_revalidate:
        return result(SERVE_STALE, False, "stale-while-revalidate")
    return result(REVALIDATE, False, "stale")

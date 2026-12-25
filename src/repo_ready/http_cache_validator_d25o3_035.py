"""Parse HTTP ``Cache-Control`` directives and decide how a cache should act (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a header value into a
frozen :class:`CacheControl` record.  Directive names are case-insensitive.
Delta-second directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``stale-if-error``) accept only non-negative decimal integers; any other value
is ignored and its text is recorded in :attr:`CacheControl.malformed` instead of
raising.  Unknown directives are ignored, as RFC 9111 requires.

:func:`current_age` implements the age calculation of RFC 9111 section 4.2.3,
and :func:`decide_cache_action` returns a :class:`CacheDecision` whose
``action`` is one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused (``no-store`` in either
  message, or a ``private`` response in a shared cache);
- ``store_fresh``: the response is fresh and may be served without validation;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``revalidate``: the stored response must be validated before use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Cache actions, in the order they are considered by the decision engine.
BYPASS = "bypass"
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
ACTIONS: tuple[str, ...] = (BYPASS, STORE_FRESH, SERVE_STALE, REVALIDATE)

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset({"no-store", "no-cache", "must-revalidate", "proxy-revalidate", "immutable", "public", "private"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent delta-seconds are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    malformed: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide_cache_action`.

    ``freshness_lifetime`` is ``None`` when the response carries no explicit
    lifetime; ``age`` is the current age the decision was based on.
    """

    action: str
    reason: str
    freshness_lifetime: int | None
    age: float


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings; drop empty items."""
    items: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        if char == "," and not in_quotes:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _check_header(header: object, label: str) -> None:
    if header is not None and not isinstance(header, str):
        raise TypeError(f"{label} must be a string or None, got {type(header).__name__}")


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty yields no directives."""
    _check_header(header, "Cache-Control header")
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    malformed: list[str] = []
    for item in _split_directives(header):
        name, has_value, raw = item.partition("=")
        name = name.strip().lower()
        raw = raw.strip()
        if len(raw) >= 2 and raw[0] == raw[-1] == '"':
            raw = raw[1:-1]
        if name in values:
            malformed.append(item)
            continue
        if name in _DELTA_DIRECTIVES:
            if has_value and _DELTA_SECONDS_RE.fullmatch(raw):
                values[name] = int(raw)
            else:
                malformed.append(item)
        elif name in _FLAG_DIRECTIVES:
            if has_value:
                malformed.append(item)
            else:
                values[name] = True
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache=bool(values.get("no-cache", False)),
        no_store=bool(values.get("no-store", False)),
        must_revalidate=bool(values.get("must-revalidate", False)),
        proxy_revalidate=bool(values.get("proxy-revalidate", False)),
        immutable=bool(values.get("immutable", False)),
        public=bool(values.get("public", False)),
        private=bool(values.get("private", False)),
        malformed=tuple(malformed),
    )


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header; return ``None`` when absent or not a non-negative integer."""
    _check_header(header, "Age header")
    if header is None:
        return None
    text = header.strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
        return None
    return int(text)


def _check_time(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age of a response (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the request was sent and the
    response received; ``date_value`` is the origin ``Date`` as epoch seconds
    (``None`` when missing, which treats the apparent age as zero); ``age_header``
    is the raw ``Age`` header, where a malformed value counts as absent.
    """
    _check_time(request_time, "request_time")
    _check_time(response_time, "response_time")
    _check_time(now, "now")
    if date_value is not None:
        _check_time(date_value, "date_value")
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    apparent_age = max(0.0, response_time - date_value) if date_value is not None else 0.0
    age_value = parse_age(age_header) or 0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int | None:
    """Return the freshness lifetime in seconds, or ``None`` when none is explicit.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache ignores
    ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age


def decide_cache_action(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: float,
) -> CacheDecision:
    """Decide how a cache should treat a stored response of current age ``age``.

    Rules are checked in this order: ``no-store`` in either message or a
    ``private`` response in a shared cache gives ``bypass``; ``no-cache`` in
    either message, an unknown lifetime, or a request ``max-age`` below the
    current age gives ``revalidate``; a fresh response gives ``store_fresh``; a
    response stale by no more than its ``stale-while-revalidate`` gives
    ``serve_stale``; anything else gives ``revalidate``.
    """
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        raise TypeError(f"age must be a number, got {type(age).__name__}")
    if age < 0:
        raise ValueError("age must not be negative")
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return decision(REVALIDATE, "no-cache")
    if lifetime is None:
        return decision(REVALIDATE, "no explicit freshness lifetime")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if age < lifetime:
        return decision(STORE_FRESH, "fresh")
    staleness = age - lifetime
    if response.stale_while_revalidate is not None and staleness <= response.stale_while_revalidate:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")

"""Parse HTTP ``Cache-Control`` directives and decide cache actions (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a header value into a
frozen :class:`CacheControl` record; directive names are case-insensitive.
Malformed directives (negative or non-integer delta-seconds, conflicting
duplicates, bad tokens) are ignored and listed in ``CacheControl.malformed``
instead of raising.  Unknown directives are ignored as RFC 9111 requires.

:func:`freshness_lifetime` applies the shared versus private cache rules
(``s-maxage`` overrides ``max-age`` only for shared caches), :func:`parse_age`
reads the ``Age`` header safely, :func:`current_age` implements the age
calculation of RFC 9111 section 4.2.3, and :func:`decide_cache_action` returns
one of :data:`ACTIONS`:

- ``store_fresh``: the response is fresh and may be stored and served;
- ``revalidate``: the response must be validated with the origin first;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``;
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
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset(
    {
        "public",
        "private",
        "no-cache",
        "no-store",
        "no-transform",
        "only-if-cached",
        "must-revalidate",
        "proxy-revalidate",
        "immutable",
    }
)
# Directives whose optional argument is a field-name list; the list is ignored.
_FIELD_LIST_DIRECTIVES = frozenset({"private", "no-cache"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means the delta is absent."""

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
    malformed: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`.

    ``stale_by`` is how many seconds past freshness the response is (``0``
    while fresh); ``reason`` is a short human-readable explanation.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int
    stale_by: int


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quote = False
    escape = False
    for char in header:
        if in_quote:
            current.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_quote = False
        elif char == ",":
            parts.append("".join(current))
            current = []
        else:
            if char == '"':
                in_quote = True
            current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(value: str) -> str | None:
    """Return the content of a quoted string, or ``None`` when it is not one."""
    if len(value) < 2 or value[0] != '"' or value[-1] != '"':
        return None
    return value[1:-1].replace("\\", "")


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value (request or response).

    ``None`` and empty headers yield the default record.  A non-string value
    raises :class:`TypeError`; malformed directives never raise.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, object] = {}
    malformed: list[str] = []
    for raw in _split_directives(header):
        part = raw.strip()
        if not part:
            continue
        name, has_value, value = part.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not _TOKEN_RE.fullmatch(name):
            malformed.append(part)
            continue
        if name in _DELTA_DIRECTIVES:
            if not has_value:
                malformed.append(part)
                continue
            if not _DELTA_RE.fullmatch(value):
                malformed.append(part)
                continue
            parsed: object = int(value)
        elif name in _FIELD_LIST_DIRECTIVES and has_value:
            if _unquote(value) is None:
                malformed.append(part)
                continue
            parsed = True
        elif name in _FLAG_DIRECTIVES:
            if has_value:
                malformed.append(part)
                continue
            parsed = True
        else:
            # Unknown extension directives are ignored (RFC 9111 section 5.2.3).
            continue
        if name in values and values[name] != parsed:
            malformed.append(part)
            values.pop(name)
            continue
        values[name] = parsed
    return CacheControl(
        max_age=values.get("max-age"),  # type: ignore[arg-type]
        s_maxage=values.get("s-maxage"),  # type: ignore[arg-type]
        stale_while_revalidate=values.get("stale-while-revalidate"),  # type: ignore[arg-type]
        stale_if_error=values.get("stale-if-error"),  # type: ignore[arg-type]
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        no_transform=bool(values.get("no-transform")),
        only_if_cached=bool(values.get("only-if-cached")),
        must_revalidate=bool(values.get("must-revalidate")),
        proxy_revalidate=bool(values.get("proxy-revalidate")),
        immutable=bool(values.get("immutable")),
        public=bool(values.get("public")),
        private=bool(values.get("private")),
        malformed=tuple(malformed),
    )


def parse_age(header: str | None) -> int | None:
    """Return the ``Age`` header as delta-seconds, or ``None`` when absent or invalid.

    Only a plain run of digits is accepted; negative, fractional, signed or
    otherwise malformed values are treated as absent (RFC 9111 section 4.2.3
    says an invalid Age must be ignored).  A non-string value raises
    :class:`TypeError`.
    """
    if header is None:
        return None
    if not isinstance(header, str):
        raise TypeError(f"Age header must be a string or None, got {type(header).__name__}")
    value = header.strip()
    if not _DELTA_RE.fullmatch(value):
        return None
    return int(value)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache uses ``s-maxage`` when present and otherwise ``max-age``;
    a private cache ignores ``s-maxage``.  Without an explicit lifetime the
    result is ``0`` (heuristic freshness is not modelled).
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    age: int | None = None,
    date: float | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the request was sent and
    the response received; ``date`` is the origin ``Date`` value and ``age``
    the parsed ``Age`` header (``None`` when absent).  Requires
    ``request_time <= response_time <= now``; otherwise :class:`ValueError`.
    """
    req = _number("request_time", request_time)
    resp = _number("response_time", response_time)
    clock = _number("now", now)
    if req > resp or resp > clock:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    if age is not None and (isinstance(age, bool) or not isinstance(age, int) or age < 0):
        raise ValueError(f"age must be a non-negative integer or None, got {age!r}")
    apparent_age = 0.0
    if date is not None:
        apparent_age = max(0.0, resp - _number("date", date))
    response_delay = resp - req
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = clock - resp
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Return the cache action for a stored ``response`` seen by ``request``.

    ``age`` is the current age in seconds (see :func:`current_age`).  Rules,
    in order: ``no-store`` on either side bypasses the cache; a private
    response is bypassed by a shared cache; ``only-if-cached`` bypasses a
    non-fresh response; ``no-cache`` on either side forces ``revalidate``; a
    fresh response is ``store_fresh``; a stale response within
    ``stale-while-revalidate`` is ``serve_stale`` unless ``must-revalidate``
    (or ``proxy-revalidate`` for shared caches) forbids it; anything else is
    ``revalidate``.
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl records")
    if isinstance(age, bool) or not isinstance(age, int) or age < 0:
        raise ValueError(f"age must be a non-negative integer, got {age!r}")
    lifetime = freshness_lifetime(response, shared=shared)
    stale_by = max(0, age - lifetime)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age, stale_by)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    fresh = age < lifetime
    if request.only_if_cached and not fresh:
        return decision(BYPASS, "only-if-cached and response is not fresh")
    if request.no_cache or response.no_cache:
        return decision(REVALIDATE, "no-cache")
    if fresh:
        return decision(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    if swr is not None and stale_by <= swr and not must_revalidate:
        return decision(SERVE_STALE, "stale within stale-while-revalidate")
    return decision(REVALIDATE, "stale")

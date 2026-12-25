"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value (request or response) into a :class:`CacheControl` record.
Directive names are matched case-insensitively.  Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``stale-if-error``,
``max-stale``, ``min-fresh``) must carry a non-negative integer; a malformed
value is recorded in :attr:`CacheControl.malformed` and ignored rather than
raising, so a broken header never crashes the cache.

:func:`freshness_lifetime` and :func:`current_age` implement the RFC 9111
sections 4.2.1 and 4.2.3 arithmetic, and :func:`decide` maps the result onto
one of the :data:`ACTIONS`:

- ``store_fresh``: the stored response is fresh and may be served;
- ``revalidate``: the stored response must be revalidated with the origin;
- ``serve_stale``: the stale response may be served while revalidating in the
  background (``stale-while-revalidate``);
- ``bypass``: the response must not be stored and the request goes to origin.

Shared caches honour ``s-maxage`` and refuse ``private`` responses; private
caches ignore ``s-maxage`` and may store ``private`` responses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Possible cache actions, in no particular order of precedence.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: RFC 9111 4.2.3: delta-seconds larger than this are clamped to it.
MAX_DELTA_SECONDS = 2147483648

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
_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds fields are ``None`` when absent or malformed.  Field-name
    lists for ``no-cache`` and ``private`` are lowercase tuples; a bare
    directive sets the boolean and leaves the tuple empty.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: the chosen action and a short reason."""

    action: str
    reason: str


@dataclass
class _Builder:
    values: dict[str, object] = field(default_factory=dict)
    unknown: list[str] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    conflicts: set[str] = field(default_factory=set)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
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
        return re.sub(r"\\(.)", r"\1", text[1:-1])
    return text


def _field_names(text: str) -> tuple[str, ...]:
    names = []
    for item in text.split(","):
        name = item.strip().lower()
        if name:
            names.append(name)
    return tuple(names)


def _store_delta(builder: _Builder, name: str, value: str | None, raw: str) -> None:
    if value is None or not _DELTA_RE.fullmatch(value):
        builder.malformed.append(raw)
        return
    number = min(int(value), MAX_DELTA_SECONDS)
    previous = builder.values.get(name)
    if name in builder.conflicts or (previous is not None and previous != number):
        # RFC 9111 4.2.1: conflicting values make the directive invalid.
        builder.conflicts.add(name)
        builder.values.pop(name, None)
        builder.malformed.append(raw)
        return
    builder.values[name] = number


def _store_fields(builder: _Builder, name: str, value: str | None, raw: str) -> None:
    if value is None:
        builder.values[name] = True
        return
    names = _field_names(_unquote(value))
    if not names:
        builder.malformed.append(raw)
        return
    existing = builder.values.get(name)
    if isinstance(existing, tuple):
        names = existing + names
    builder.values[name] = names


def _store_flag(builder: _Builder, name: str, value: str | None, raw: str) -> None:
    if value is not None:
        builder.malformed.append(raw)
        return
    builder.values[name] = True


_FLAG_NAMES = {
    "no-store": "no_store",
    "no-transform": "no_transform",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "only-if-cached": "only_if_cached",
    "immutable": "immutable",
    "public": "public",
}
_DELTA_FIELDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
    "max-stale": "max_stale",
    "min-fresh": "min_fresh",
}


def _apply(builder: _Builder, raw: str) -> None:
    item = raw.strip()
    if not item:
        return
    if "=" in item:
        name_part, _, value_part = item.partition("=")
        name = name_part.strip().lower()
        value = value_part.strip()
    else:
        name, value = item.lower(), None
    if not _TOKEN_RE.fullmatch(name):
        builder.malformed.append(raw.strip())
        return
    if name in _DELTA_DIRECTIVES:
        if value is not None:
            value = _unquote(value)
        if name in _DELTA_FIELDS:
            _store_delta(builder, _DELTA_FIELDS[name], value, raw.strip())
        return
    if name in ("no-cache", "private"):
        key = "no_cache" if name == "no-cache" else "private"
        fields_key = key + "_fields"
        if value is None:
            builder.values[key] = True
        else:
            builder.values[key] = True
            _store_fields(builder, fields_key, value, raw.strip())
        return
    if name in _FLAG_NAMES:
        _store_flag(builder, _FLAG_NAMES[name], value, raw.strip())
        return
    builder.unknown.append(name)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or empty yields defaults.

    Malformed directives never raise: they are listed in ``malformed`` and
    otherwise ignored.  Non-string input raises :class:`TypeError`.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    builder = _Builder()
    for part in _split_directives(header):
        _apply(builder, part)
    values = builder.values
    return CacheControl(
        max_age=values.get("max_age"),
        s_maxage=values.get("s_maxage"),
        stale_while_revalidate=values.get("stale_while_revalidate"),
        stale_if_error=values.get("stale_if_error"),
        max_stale=values.get("max_stale"),
        min_fresh=values.get("min_fresh"),
        no_cache=bool(values.get("no_cache", False)),
        no_cache_fields=values.get("no_cache_fields", ()),
        no_store=bool(values.get("no_store", False)),
        no_transform=bool(values.get("no_transform", False)),
        must_revalidate=bool(values.get("must_revalidate", False)),
        proxy_revalidate=bool(values.get("proxy_revalidate", False)),
        only_if_cached=bool(values.get("only_if_cached", False)),
        immutable=bool(values.get("immutable", False)),
        public=bool(values.get("public", False)),
        private=bool(values.get("private", False)),
        private_fields=values.get("private_fields", ()),
        unknown=tuple(builder.unknown),
        malformed=tuple(builder.malformed),
    )


def _non_negative(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    return value


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header (RFC 9111 5.1); ``None`` when absent or malformed.

    Only a non-empty run of ASCII digits is accepted, so negative or
    non-integer values are rejected without raising.
    """
    if value is None or not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    expires_minus_date: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Otherwise ``expires_minus_date`` is used when given.
    With no explicit lifetime the response is treated as stale (``0``).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_minus_date is not None:
        if isinstance(expires_minus_date, bool) or not isinstance(expires_minus_date, (int, float)):
            raise TypeError(f"expires_minus_date must be a number, got {type(expires_minus_date).__name__}")
        # A negative difference means the response expired before its Date.
        return max(0, int(expires_minus_date))
    return 0


def current_age(
    *,
    date_value: float,
    response_time: float,
    request_time: float,
    now: float,
    age_value: int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` when absent or
    malformed).  Times are seconds since the epoch.  ``request_time`` and
    ``response_time`` bound the response delay; ``now`` must not precede
    ``response_time``.
    """
    date_value = _non_negative("date_value", date_value)
    response_time = _non_negative("response_time", response_time)
    request_time = _non_negative("request_time", request_time)
    now = _non_negative("now", now)
    if response_time < request_time:
        raise ValueError("response_time must not be before request_time")
    if now < response_time:
        raise ValueError("now must not be before response_time")
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool = False,
    age: float,
    lifetime: float,
) -> CacheDecision:
    """Choose the cache action for a stored response (RFC 9111 and RFC 5861).

    Precedence: ``no-store`` on either side bypasses; a ``private`` response
    bypasses a shared cache; ``no-cache`` on either side revalidates.  Then
    freshness is checked against ``lifetime`` and the request's ``max-age`` and
    ``min-fresh``.  A stale response may be served only while within
    ``stale-while-revalidate`` (or the request's ``max-stale``), and never when
    ``must-revalidate`` applies.  Everything else revalidates.
    """
    age = _non_negative("age", age)
    lifetime = _non_negative("lifetime", lifetime)
    if request is None:
        request = CacheControl()
    if response.no_store or request.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "request max-age exceeded")
    remaining = lifetime - age
    if remaining > 0 and (request.min_fresh is None or remaining >= request.min_fresh):
        return CacheDecision(STORE_FRESH, "fresh")
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return CacheDecision(REVALIDATE, "must-revalidate")
    staleness = age - lifetime
    if response.stale_while_revalidate is not None and staleness <= response.stale_while_revalidate:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    if request.max_stale is not None and staleness <= request.max_stale:
        return CacheDecision(SERVE_STALE, "request max-stale")
    return CacheDecision(REVALIDATE, "stale")

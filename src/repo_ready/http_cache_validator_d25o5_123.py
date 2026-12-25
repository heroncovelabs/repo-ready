"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value (request or response) into a :class:`CacheControl` record;
:func:`parse_age` reads an ``Age`` header; :func:`current_age` implements the
age calculation of RFC 9111 section 4.2.3; :func:`freshness_lifetime` picks the
lifetime for a shared or private cache; and :func:`decide` returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`:

- ``store_fresh``: the response is storable and fresh; serve it from cache.
- ``serve_stale``: the response is stale but inside its ``stale-while-revalidate``
  window; serve it now while a revalidation runs in the background.
- ``revalidate``: the cached copy must be validated with the origin first.
- ``bypass``: the cache must neither serve nor store the response.

Directive names are case-insensitive.  Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``stale-if-error``)
accept only non-negative decimal integers; any other value, and conflicting
duplicates, are ignored and their names are recorded in
:attr:`CacheControl.invalid`.  Heuristic freshness (no explicit lifetime) and
the ``Expires`` header are not modelled: without ``max-age``/``s-maxage`` a
response has a freshness lifetime of 0.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Possible decision actions.
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
_FLAGS = ("no-store", "must-revalidate", "proxy-revalidate", "immutable", "public")
_FIELD_LIST = ("no-cache", "private")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or invalid.  ``invalid``
    lists the names of directives that were malformed or conflicting.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``freshness_lifetime`` and ``age`` are the values used, in seconds.
    ``reason`` is a short fixed phrase explaining the action.
    """

    action: str
    freshness_lifetime: int
    age: int
    reason: str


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


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return value


def _parse_seconds(value: str) -> int | None:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed."""
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value.

    Returns the non-negative integer number of seconds, or ``None`` when the
    header is absent, empty, negative, non-integer or otherwise malformed.
    """
    if value is None:
        return None
    return _parse_seconds(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty/blank value yields the default :class:`CacheControl`.
    Malformed or conflicting directives never raise; they are listed in
    ``invalid`` and otherwise ignored.  Unrecognised directive names are
    listed in ``unknown``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")

    values: dict[str, object] = {}
    invalid: list[str] = []
    unknown: list[str] = []

    for raw in _split_directives(header):
        item = raw.strip()
        if not item:
            continue
        name, has_value, value = item.partition("=")[0], "=" in item, item.partition("=")[2]
        name = name.strip().lower()
        value = value.strip()
        if not name:
            invalid.append(item)
            continue
        if name in _DELTA_SECONDS:
            seconds = _parse_seconds(_unquote(value)) if has_value else None
            if seconds is None:
                invalid.append(name)
            elif name in values and values[name] != seconds:
                invalid.append(name)
                values[name] = None
            elif name not in values:
                values[name] = seconds
        elif name in _FIELD_LIST:
            if has_value and not value:
                invalid.append(name)
            else:
                values[name] = True
        elif name in _FLAGS:
            if has_value:
                invalid.append(name)
            else:
                values[name] = True
        else:
            unknown.append(name)

    def delta(key: str) -> int | None:
        found = values.get(key)
        return found if isinstance(found, int) else None

    def flag(key: str) -> bool:
        return values.get(key) is True

    return CacheControl(
        max_age=delta("max-age"),
        s_maxage=delta("s-maxage"),
        stale_while_revalidate=delta("stale-while-revalidate"),
        stale_if_error=delta("stale-if-error"),
        no_cache=flag("no-cache"),
        no_store=flag("no-store"),
        must_revalidate=flag("must-revalidate"),
        proxy_revalidate=flag("proxy-revalidate"),
        immutable=flag("immutable"),
        private=flag("private"),
        public=flag("public"),
        invalid=tuple(sorted(set(invalid))),
        unknown=tuple(sorted(set(unknown))),
    )


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def current_age(
    *,
    now: int,
    response_time: int,
    request_time: int,
    date_value: int | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date_value`` is the ``Date`` header as epoch seconds (``None`` when
    absent, treated as ``response_time``); ``age_value`` is the parsed ``Age``
    header (``None`` treated as 0).  Times must satisfy
    ``request_time <= response_time <= now``.
    """
    now = _check_seconds("now", now)
    response_time = _check_seconds("response_time", response_time)
    request_time = _check_seconds("request_time", request_time)
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    if date_value is None:
        date_value = response_time
    else:
        date_value = _check_seconds("date_value", date_value)
    age_value = 0 if age_value is None else _check_seconds("age_value", age_value)
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  With neither directive the lifetime is 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def decide(
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Return the cache action for a stored response of ``age`` seconds.

    Precedence: ``no-store`` (request or response) forces ``bypass``; a
    ``private`` response is bypassed by a shared cache; ``no-cache`` on either
    side forces ``revalidate``; a request ``max-age`` caps the lifetime; a fresh
    response is ``store_fresh``; a stale response inside its
    ``stale-while-revalidate`` window is ``serve_stale`` (not allowed under
    ``must-revalidate``, or ``proxy-revalidate`` for shared caches); anything
    else is ``revalidate``.
    """
    age = _check_seconds("age", age)
    lifetime = freshness_lifetime(response, shared=shared)
    request_cc = request if request is not None else CacheControl()

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request_cc.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache or request_cc.no_cache:
        return result(REVALIDATE, "no-cache")
    if request_cc.max_age is not None:
        lifetime = min(lifetime, request_cc.max_age)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, lifetime, age, "fresh")
    stale_window = response.stale_while_revalidate
    may_serve_stale = not response.must_revalidate and not (shared and response.proxy_revalidate)
    if may_serve_stale and stale_window is not None and age - lifetime < stale_window:
        return CacheDecision(SERVE_STALE, lifetime, age, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, lifetime, age, "stale")

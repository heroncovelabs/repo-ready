"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Public surface:

- :func:`parse_cache_control` turns one or more ``Cache-Control`` header
  values into a :class:`CacheControl`. Directive names are case-insensitive.
- :func:`freshness_lifetime` returns the freshness lifetime of a response for
  a shared or a private cache (``None`` when the freshness information is
  malformed).
- :func:`current_age` computes the current age of a stored response
  (RFC 9111, section 4.2.3).
- :func:`evaluate_cache_action` combines request and response directives with
  the ages into a :class:`CacheDecision` whose ``action`` is one of
  :data:`ACTIONS`:

  ``store_fresh``
      the response is fresh; store it and serve it from the cache;
  ``serve_stale``
      the response is stale but may be served while it is revalidated in the
      background (``stale-while-revalidate``);
  ``revalidate``
      the cache must send the request to the origin (conditional request);
  ``bypass``
      the cache must neither store nor serve the response (``no-store``, or a
      ``private`` response in a shared cache).

Malformed input never raises. A delta-seconds value is malformed when it is
missing, negative, or contains anything other than the digits 0 to 9 (it may
be enclosed in double quotes). Values above ``2**31`` count as ``2**31``.
A malformed freshness directive makes the response stale: in a shared cache a
malformed ``s-maxage`` does not fall back to ``max-age``; a private cache
ignores ``s-maxage`` entirely, malformed or not. A malformed
``stale-while-revalidate`` is ignored, so the response is revalidated rather
than served stale.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "ACTIONS",
    "DELTA_SECONDS_MAX",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

DELTA_SECONDS_MAX = 2**31

_DIGITS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent or malformed; the names of malformed directives are listed in
    ``malformed``. ``unknown`` lists directive names not understood here.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate_cache_action`."""

    action: str
    freshness_lifetime: int | None
    current_age: float
    reason: str


def parse_delta_seconds(raw: str | None) -> int | None:
    """Return the delta-seconds value of ``raw``, or ``None`` if malformed.

    ``None`` input (a missing value) is malformed. Surrounding double quotes
    are allowed. The result is clamped to :data:`DELTA_SECONDS_MAX`.
    """
    if not isinstance(raw, str):
        return None
    value = raw
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), DELTA_SECONDS_MAX)


def parse_age_header(raw: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when missing or malformed.

    Unlike directive values, the ``Age`` header value takes no quotes.
    """
    if raw is None:
        return None
    value = raw.strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), DELTA_SECONDS_MAX)


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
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
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(headers: str | Iterable[str] | None) -> CacheControl:
    """Parse one ``Cache-Control`` header value or several header lines.

    Never raises. Conflicting values for the same age directive (for example
    two different ``max-age`` values) are treated as malformed, as RFC 9111
    section 4.2.1 requires.
    """
    if headers is None:
        return CacheControl()
    if isinstance(headers, str):
        lines: list[str] = [headers]
    else:
        lines = [line for line in headers if isinstance(line, str)]

    tokens: list[str] = []
    for line in lines:
        tokens.extend(_split_directives(line))

    age_values: dict[str, list[int | None]] = {name: [] for name in _AGE_DIRECTIVES}
    flags: dict[str, bool] = {attr: False for attr in _FLAG_DIRECTIVES.values()}
    malformed: list[str] = []
    unknown: list[str] = []

    for token in tokens:
        name, has_value, value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _AGE_DIRECTIVES:
            age_values[name].append(parse_delta_seconds(value if has_value else None))
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") do not change
            # the flag's meaning here, so they are accepted and ignored.
            flags[_FLAG_DIRECTIVES[name]] = True
        else:
            if name not in unknown:
                unknown.append(name)

    resolved: dict[str, int | None] = {}
    for name in _AGE_DIRECTIVES:
        seen = age_values[name]
        if not seen:
            resolved[name] = None
            continue
        if any(v is None for v in seen) or len(set(seen)) > 1:
            resolved[name] = None
            malformed.append(name)
        else:
            resolved[name] = seen[0]

    return CacheControl(
        max_age=resolved["max-age"],
        s_maxage=resolved["s-maxage"],
        stale_while_revalidate=resolved["stale-while-revalidate"],
        malformed=tuple(malformed),
        unknown=tuple(unknown),
        **flags,
    )


def _as_cache_control(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(cc: CacheControl | str | Iterable[str] | None, *, shared: bool) -> int | None:
    """Return the freshness lifetime in seconds for a shared or private cache.

    Shared caches use ``s-maxage`` when it is present and valid, otherwise
    ``max-age``. Private caches ignore ``s-maxage``. Returns ``0`` when no
    freshness information applies and ``None`` when the applicable freshness
    directive is malformed (the response is then stale).
    """
    cc = _as_cache_control(cc)
    if shared:
        if "s-maxage" in cc.malformed:
            return None
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return None
    return cc.max_age if cc.max_age is not None else 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
    date_value: float | None = None,
) -> float:
    """Current age of a stored response (RFC 9111, section 4.2.3).

    Times are epoch seconds. ``age_value`` is the parsed ``Age`` header and
    ``date_value`` the parsed ``Date`` header (``None`` when absent).
    """
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def evaluate_cache_action(
    request: CacheControl | str | Iterable[str] | None,
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response for a new request.

    ``shared`` selects shared-cache rules. A malformed ``Age`` header is
    treated as ``2**31`` seconds, which makes the response stale. Rules are
    applied in this order:

    1. ``no-store`` on the request or the response: ``bypass``. This takes
       precedence over every other directive.
    2. A ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or response: ``revalidate``.
    4. A request ``max-age`` that the current age exceeds (or is malformed):
       ``revalidate``.
    5. A fresh response (age below the freshness lifetime): ``store_fresh``.
    6. A stale response with a malformed freshness directive: ``revalidate``.
    7. A stale response with ``must-revalidate`` or, in a shared cache,
       ``proxy-revalidate``: ``revalidate``.
    8. A stale response still inside its ``stale-while-revalidate`` window:
       ``serve_stale``.
    9. Otherwise: ``revalidate``.
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)

    if age_header is None:
        age_value = 0
    else:
        parsed_age = parse_age_header(age_header)
        age_value = DELTA_SECONDS_MAX if parsed_age is None else parsed_age

    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        age_value=age_value,
        date_value=date_value,
    )
    lifetime = freshness_lifetime(resp, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return decision("bypass", "request no-store")
    if resp.no_store:
        return decision("bypass", "response no-store")
    if shared and resp.private:
        return decision("bypass", "private response in shared cache")
    if req.no_cache:
        return decision("revalidate", "request no-cache")
    if resp.no_cache:
        return decision("revalidate", "response no-cache")
    if "max-age" in req.malformed:
        return decision("revalidate", "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return decision("revalidate", "current age exceeds request max-age")

    if lifetime is None:
        return decision("revalidate", "malformed freshness directive")
    if age < lifetime:
        return decision("store_fresh", "fresh")

    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return decision("revalidate", "stale and must-revalidate")
    swr = resp.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision("serve_stale", "stale within stale-while-revalidate window")
    return decision("revalidate", "stale")

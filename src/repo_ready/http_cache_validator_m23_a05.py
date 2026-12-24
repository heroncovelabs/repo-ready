"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` header into a :class:`CacheControl`.  Directive
names are case-insensitive.  Malformed directives (a negative or non-integer
delta-seconds value, a missing required value, or a repeated numeric
directive with a different value) are skipped and recorded in
:attr:`CacheControl.errors`; parsing never raises for header content.

:func:`freshness_lifetime` and :func:`current_age` compute the freshness
lifetime and current age of a stored response (RFC 9111 sections 4.2.1 and
4.2.3).  :func:`decide_action` returns one of the deterministic actions
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``, honouring
whether the cache is shared or private.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_SECONDS = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = {
    "max-age",
    "s-maxage",
    "max-stale",
    "min-fresh",
    "stale-while-revalidate",
    "stale-if-error",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Absent directives are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    max_stale: Optional[float] = None  # float("inf") when given without a value
    min_fresh: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    stale_if_error: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    only_if_cached: bool = False
    errors: Tuple[str, ...] = ()


def _split_directives(header: str) -> list:
    """Split on commas that are outside quoted strings."""
    parts = []
    current = []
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def parse_age(value: Optional[str]) -> Optional[int]:
    """Return the integer ``Age`` header value, or ``None`` when absent or malformed."""
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    return int(text)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value (request or response).

    ``None`` or an empty string yields an empty :class:`CacheControl`.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    values: dict = {}
    flags = {
        "no-cache": False,
        "no-store": False,
        "no-transform": False,
        "must-revalidate": False,
        "proxy-revalidate": False,
        "private": False,
        "public": False,
        "immutable": False,
        "only-if-cached": False,
    }
    errors = []

    for raw in _split_directives(header):
        token = raw.strip()
        if not token:
            continue
        name, sep, value = token.partition("=")
        name = name.strip().lower()
        value = _unquote(value.strip())

        if name in flags:
            # Field-specific forms such as private="Set-Cookie" apply the
            # directive to the whole response, which is the conservative reading.
            flags[name] = True
            continue

        if name not in _NUMERIC_DIRECTIVES:
            errors.append(f"unknown directive: {name}")
            continue

        if name == "max-stale" and not sep:
            if "max-stale" in values:
                errors.append("duplicate directive: max-stale")
            else:
                values["max-stale"] = float("inf")
            continue

        if not sep:
            errors.append(f"{name} requires a value")
            continue
        if not _DELTA_SECONDS.fullmatch(value):
            errors.append(f"invalid {name} value: {value!r}")
            continue
        if name in values:
            errors.append(f"duplicate directive: {name}")
            continue
        values[name] = int(value)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        max_stale=values.get("max-stale"),
        min_fresh=values.get("min-fresh"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        no_transform=flags["no-transform"],
        must_revalidate=flags["must-revalidate"],
        proxy_revalidate=flags["proxy-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        only_if_cached=flags["only-if-cached"],
        errors=tuple(errors),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` in preference to ``max-age``.  Without
    either directive the lifetime is ``0`` (no heuristic freshness).
    """
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    age_header: Optional[str],
    date: Optional[int],
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date`` is the response ``Date`` as epoch seconds; when absent the
    response time is used.  A malformed ``Age`` header is ignored.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (parse_age(age_header) or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    freshness: int,
    age: int,
) -> str:
    """Return ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.

    ``no-store`` on either side wins over every other directive.  A shared
    cache never stores a ``private`` response.  Stale responses may be served
    only when the response does not require revalidation, and only within the
    ``stale-while-revalidate`` window or the request's ``max-stale`` allowance.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE

    remaining = freshness - age
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if request.min_fresh is not None and remaining < request.min_fresh:
        return REVALIDATE
    if remaining > 0:
        return STORE_FRESH

    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    if must_revalidate:
        return REVALIDATE

    staleness = -remaining
    swr = response.stale_while_revalidate
    if swr is not None and staleness <= swr:
        return SERVE_STALE
    if request.max_stale is not None and staleness <= request.max_stale:
        return SERVE_STALE
    return REVALIDATE

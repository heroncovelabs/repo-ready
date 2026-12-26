"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  Nothing here performs I/O; callers pass header values
and timestamps in and receive a :class:`CacheDecision` back.

Rules implemented
-----------------
* Directive names are case-insensitive.  Values may be wrapped in double
  quotes.
* A delta-seconds value is valid only when it is one or more ASCII digits.
  Values above ``2**31`` count as ``2**31`` (RFC 9111, 1.2.2).  Anything else
  (missing value, negative, signed, fractional, non-digit text) is malformed.
* A malformed ``max-age`` or ``s-maxage`` makes the response stale (freshness
  lifetime 0).  In a shared cache a malformed ``s-maxage`` does not fall back
  to ``max-age``.  A private cache ignores ``s-maxage`` altogether.
* Conflicting duplicate ``max-age`` or ``s-maxage`` values are malformed.
* A malformed ``Age`` header makes the response stale, because its current
  age cannot be known.
* ``no-store`` in either the request or the response takes precedence over
  every other directive: the action is ``bypass``.

Actions
-------
``store_fresh``
    The response is fresh and may be stored and served.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window.
``revalidate``
    The cache must contact the origin before using the stored response.
``bypass``
    The response must neither be stored nor served from the cache.
"""

from __future__ import annotations

import email.utils
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
    "parse_http_date",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``malformed`` lists the lower-case names of directives whose value was
    missing or invalid.  Those directives carry no value (``None``).
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: Optional[int]
    stale: bool


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return a delta-seconds value, or ``None`` when it is malformed.

    Surrounding whitespace and one pair of double quotes are allowed.  The
    result is clamped to :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    text = _unquote(value.strip()).strip()
    if not text or any(ch not in _DIGITS for ch in text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_http_date(value: Optional[str]) -> Optional[int]:
    """Return an HTTP-date as a Unix timestamp, or ``None`` when invalid."""
    if value is None or not value.strip():
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return int(parsed.timestamp())


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value.  Never raises on bad input."""
    if not header:
        return CacheControl()

    values: dict[str, Optional[int]] = {}
    flags: dict[str, bool] = {}
    malformed: set[str] = set()

    for raw in _split_directives(header):
        raw = raw.strip()
        if not raw:
            continue
        name, sep, value = raw.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value = value.strip() if sep else None

        if name in ("max-age", "s-maxage", "stale-while-revalidate"):
            parsed = parse_delta_seconds(value)
            if parsed is None:
                malformed.add(name)
                continue
            if name in malformed:
                continue
            if name in values and values[name] != parsed:
                # Conflicting duplicates cannot be trusted.
                malformed.add(name)
                continue
            values[name] = parsed
        else:
            flags[name] = True

    return CacheControl(
        max_age=None if "max-age" in malformed else values.get("max-age"),
        s_maxage=None if "s-maxage" in malformed else values.get("s-maxage"),
        stale_while_revalidate=(
            None
            if "stale-while-revalidate" in malformed
            else values.get("stale-while-revalidate")
        ),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        must_revalidate=flags.get("must-revalidate", False),
        proxy_revalidate=flags.get("proxy-revalidate", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        malformed=frozenset(malformed),
    )


def freshness_lifetime(
    cc: CacheControl,
    *,
    shared: bool,
    date: Optional[str] = None,
    expires: Optional[str] = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111, 4.2.1).

    Shared caches prefer ``s-maxage``; private caches ignore it.  A malformed
    directive yields 0.  With no explicit directive, ``Expires`` minus
    ``Date`` is used; an invalid or missing ``Date`` or ``Expires`` gives 0.
    Heuristic freshness is not computed.
    """
    if shared and "s-maxage" in cc.malformed:
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    if expires is None:
        return 0
    expires_at = parse_http_date(expires)
    if expires_at is None:
        # An invalid Expires value means "already expired".
        return 0
    date_at = parse_http_date(date)
    if date_at is None:
        return 0
    return max(0, expires_at - date_at)


def current_age(
    *,
    age: Optional[str],
    date: Optional[str],
    request_time: float,
    response_time: float,
    now: float,
) -> Optional[int]:
    """Return the current age in whole seconds (RFC 9111, 4.2.3).

    Returns ``None`` when the ``Age`` header is malformed.  The caller must
    then treat the response as stale.
    """
    if age is None or not age.strip():
        age_value = 0
    else:
        parsed = parse_delta_seconds(age)
        if parsed is None:
            return None
        age_value = parsed

    date_at = parse_http_date(date)
    if date_at is None:
        date_at = response_time
    apparent_age = max(0.0, response_time - date_at)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    *,
    request_cache_control: Optional[str],
    response_cache_control: Optional[str],
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[str] = None,
    expires: Optional[str] = None,
    age: Optional[str] = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    ``shared`` selects shared-cache rules (``s-maxage``, ``proxy-revalidate``,
    no storage of ``private`` responses).  Times are Unix seconds.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(
        resp, shared=shared, date=date, expires=expires
    )
    age_now = current_age(
        age=age,
        date=date,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def done(action: str, reason: str, stale: bool) -> CacheDecision:
        return CacheDecision(
            action=action,
            reason=reason,
            freshness_lifetime=lifetime,
            current_age=age_now,
            stale=stale,
        )

    if req.no_store:
        return done(BYPASS, "request has no-store", False)
    if resp.no_store:
        return done(BYPASS, "response has no-store", False)
    if shared and resp.private:
        return done(BYPASS, "private response in shared cache", False)

    if req.is_malformed("max-age"):
        return done(REVALIDATE, "malformed request max-age", False)
    if req.no_cache:
        return done(REVALIDATE, "request has no-cache", False)
    if resp.no_cache:
        return done(REVALIDATE, "response has no-cache", False)
    if age_now is None:
        return done(REVALIDATE, "malformed Age header", False)

    if req.max_age is not None and age_now > req.max_age:
        return done(REVALIDATE, "current age exceeds request max-age", True)

    if lifetime > age_now:
        return done(STORE_FRESH, "response is fresh", False)

    overdue = age_now - lifetime
    swr = resp.stale_while_revalidate or 0
    may_serve_stale = not (
        resp.must_revalidate or (shared and resp.proxy_revalidate)
    )
    if may_serve_stale and swr > 0 and overdue <= swr:
        return done(SERVE_STALE, "stale within stale-while-revalidate", True)
    return done(REVALIDATE, "response is stale", True)

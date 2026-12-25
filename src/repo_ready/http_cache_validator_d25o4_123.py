"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record; directive names are matched
case-insensitively.  Malformed age directives (negative, non-integer or
duplicated values) are recorded in ``malformed`` and ignored rather than
raising, so a hostile header cannot crash the engine.

:func:`decide` combines request and response directives with the response
timing facts (``age``, ``date``, ``expires``) and returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`:

- ``store_fresh``: the response may be stored and served as fresh;
- ``revalidate``: the stored response must be validated before use;
- ``serve_stale``: a stale response may be served while it revalidates
  (``stale-while-revalidate``);
- ``bypass``: the response must not be stored or served from cache.

Shared caches use ``s-maxage`` in preference to ``max-age`` and refuse
``private`` responses; private caches ignore ``s-maxage`` and may store
``private`` responses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "freshness_lifetime",
    "current_age",
    "decide",
]

#: Possible cache actions, in documentation order.
ACTIONS: tuple[str, ...] = ("store_fresh", "revalidate", "serve_stale", "bypass")

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "private", "public", "must-revalidate", "immutable", "proxy-revalidate", "only-if-cached", "must-understand", "no-transform")
_INTEGER_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Age fields are ``None`` when absent or malformed.  ``malformed`` lists the
    names of age directives whose values were rejected.  ``flags`` holds the
    lower-cased names of every boolean directive that was present.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    flags: frozenset[str] = frozenset()
    malformed: tuple[str, ...] = ()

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
    """Result of :func:`decide`.

    ``freshness_lifetime`` and ``age`` are in seconds; ``reason`` is a short
    fixed string explaining the action.
    """

    action: str
    freshness_lifetime: int
    age: int
    reason: str


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` or an empty string yields an empty :class:`CacheControl`.
    Directives are split on commas; surrounding whitespace is ignored and
    quoted-string values such as ``max-age="60"`` are unquoted.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(value).__name__}")
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    bad: set[str] = set()
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if len(arg) >= 2 and arg[0] == arg[-1] == '"':
            arg = arg[1:-1]
        if name in _AGE_DIRECTIVES:
            if name in bad:
                continue
            if not sep or not _INTEGER_RE.fullmatch(arg):
                bad.add(name)
                malformed.append(name)
                ages[name] = None
                continue
            if name in ages and ages[name] != int(arg):
                # Repeated age directives are only valid when the values agree.
                bad.add(name)
                malformed.append(name)
                ages[name] = None
                continue
            ages[name] = int(arg)
        elif name in _FLAG_DIRECTIVES and not sep:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        stale_if_error=ages.get("stale-if-error"),
        flags=frozenset(flags),
        malformed=tuple(dict.fromkeys(malformed)),
    )


def parse_age_header(value: str | None) -> int | None:
    """Return the ``Age`` header as whole seconds, or ``None`` when absent or malformed.

    Only a plain run of ASCII digits is accepted, so negative, fractional and
    non-numeric values are rejected without raising.
    """
    if value is None or not isinstance(value, str):
        return None
    text = value.strip()
    if not _INTEGER_RE.fullmatch(text):
        return None
    return int(text)


def _parse_http_date(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def freshness_lifetime(
    response: str | CacheControl | None,
    *,
    shared: bool = False,
    date: str | None = None,
    expires: str | None = None,
) -> int:
    """Return the freshness lifetime of a response in seconds (RFC 9111 4.2.1).

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  Without either directive, ``Expires``
    minus ``Date`` is used; an unparseable or missing date gives ``0``.
    """
    cc = response if isinstance(response, CacheControl) else parse_cache_control(response)
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    expires_at = _parse_http_date(expires)
    date_at = _parse_http_date(date)
    if expires_at is None or date_at is None:
        return 0
    return max(0, int((expires_at - date_at).total_seconds()))


def current_age(
    *,
    age_value: int | None,
    date_value: datetime | None,
    request_time: datetime,
    response_time: datetime,
    now: datetime,
) -> int:
    """Return the current age of a stored response in seconds (RFC 9111 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` when absent or
    malformed).  Clock skew is clamped: intervals are never negative.
    """
    for label, moment in (("request_time", request_time), ("response_time", response_time), ("now", now)):
        if not isinstance(moment, datetime):
            raise TypeError(f"{label} must be a datetime, got {type(moment).__name__}")
    if age_value is not None and (not isinstance(age_value, int) or age_value < 0):
        raise ValueError("age_value must be a non-negative integer or None")
    apparent_age = 0
    if date_value is not None:
        apparent_age = max(0, int((response_time - date_value).total_seconds()))
    response_delay = max(0, int((response_time - request_time).total_seconds()))
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, int((now - response_time).total_seconds()))
    return corrected_initial_age + resident_time


def decide(
    request: str | None,
    response: str | None,
    *,
    shared: bool = False,
    age: int,
    lifetime: int,
) -> CacheDecision:
    """Decide what a cache should do with a response (RFC 9111 sections 3-4).

    ``age`` and ``lifetime`` are seconds, normally from :func:`current_age`
    and :func:`freshness_lifetime`.  Precedence: ``no-store`` (request or
    response) bypasses; a ``private`` response bypasses a shared cache;
    ``no-cache`` on the request or response forces revalidation; a fresh
    response is stored; a stale response may be served only within a
    ``stale-while-revalidate`` window and never when ``must-revalidate`` is
    set; otherwise it must be revalidated.
    """
    if not isinstance(age, int) or isinstance(age, bool) or age < 0:
        raise ValueError("age must be a non-negative integer")
    if not isinstance(lifetime, int) or isinstance(lifetime, bool) or lifetime < 0:
        raise ValueError("lifetime must be a non-negative integer")
    req = parse_cache_control(request)
    resp = parse_cache_control(response)
    if req.no_store or resp.no_store:
        return CacheDecision("bypass", lifetime, age, "no-store")
    if shared and resp.private:
        return CacheDecision("bypass", lifetime, age, "private response in shared cache")
    if req.no_cache:
        return CacheDecision("revalidate", lifetime, age, "request no-cache")
    if resp.no_cache:
        return CacheDecision("revalidate", lifetime, age, "response no-cache")
    if age < lifetime:
        return CacheDecision("store_fresh", lifetime, age, "fresh")
    swr = resp.stale_while_revalidate
    if swr is not None and not resp.must_revalidate and age < lifetime + swr:
        return CacheDecision("serve_stale", lifetime, age, "within stale-while-revalidate")
    return CacheDecision("revalidate", lifetime, age, "stale")

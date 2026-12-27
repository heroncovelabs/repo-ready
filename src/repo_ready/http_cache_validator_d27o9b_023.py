"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module is pure: every time input is passed explicitly (epoch seconds), so
decisions are deterministic and easy to test.

Malformed age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``
and the ``Age`` header) are missing values, negative values, or values holding
anything other than ASCII digits (optionally wrapped in double quotes). A
malformed freshness directive makes the response stale; it never falls back to
another directive. Values above 2**31 are clamped to 2**31 (RFC 9111, 1.2.2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Mapping

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide",
]

MAX_DELTA_SECONDS = 2**31

# Directives whose value must be a delta-seconds integer when present.
_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})

_DIGITS = re.compile(r"[0-9]+")


class _Malformed(ValueError):
    """Raised for a delta-seconds value that is not a non-negative integer."""


def parse_delta_seconds(value: str | None) -> int:
    """Return a delta-seconds value as an int, clamped to ``MAX_DELTA_SECONDS``.

    Surrounding whitespace and one pair of double quotes are allowed. Anything
    else (missing, empty, signed, fractional, non-ASCII digits) raises
    ``ValueError``.
    """
    if value is None:
        raise _Malformed("missing value")
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        raise _Malformed(f"not a delta-seconds value: {value!r}")
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a Cache-Control header on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if in_quotes:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_quotes = False
        elif char == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
            if char == '"':
                in_quotes = True
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``directives`` maps lowercased directive names to their raw argument (or
    ``None`` when the directive has no ``=`` part). ``malformed`` lists age
    directives whose value was rejected.
    """

    directives: Mapping[str, str | None] = field(default_factory=dict)
    malformed: frozenset[str] = frozenset()

    def has(self, name: str) -> bool:
        return name.lower() in self.directives

    def is_malformed(self, name: str) -> bool:
        return name.lower() in self.malformed

    def seconds(self, name: str) -> int | None:
        """Return the clamped integer value of an age directive.

        ``None`` means the directive is absent. A malformed directive raises
        ``ValueError``; callers decide how to treat that (see ``is_malformed``).
        """
        key = name.lower()
        if key not in self.directives:
            return None
        return parse_delta_seconds(self.directives[key])

    @property
    def no_cache(self) -> bool:
        return self.has("no-cache")

    @property
    def no_store(self) -> bool:
        return self.has("no-store")

    @property
    def private(self) -> bool:
        return self.has("private")

    @property
    def public(self) -> bool:
        return self.has("public")

    @property
    def immutable(self) -> bool:
        return self.has("immutable")

    @property
    def must_revalidate(self) -> bool:
        return self.has("must-revalidate")


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value (request or response).

    Directive names are case-insensitive. Unknown directives are kept in
    ``directives`` but otherwise ignored. Never raises on malformed input.
    """
    directives: dict[str, str | None] = {}
    malformed: set[str] = set()
    if not header:
        return CacheControl()
    for part in _split_directives(header):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        arg = raw.strip() if sep else None
        if name in directives:
            continue  # first occurrence wins
        directives[name] = arg
        if name in _AGE_DIRECTIVES:
            try:
                parse_delta_seconds(arg)
            except ValueError:
                malformed.add(name)
    return CacheControl(directives=directives, malformed=frozenset(malformed))


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


def _http_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def freshness_lifetime(
    response_cc: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: str | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111, 4.2.1).

    A shared cache uses ``s-maxage`` before ``max-age``; a private cache ignores
    ``s-maxage``. A malformed directive yields 0 (stale). ``Expires`` is only
    consulted when neither age directive applies.
    """
    if shared and response_cc.has("s-maxage"):
        return _lifetime_from_directive(response_cc, "s-maxage")
    if response_cc.has("max-age"):
        return _lifetime_from_directive(response_cc, "max-age")
    if expires is None:
        return 0
    expires_at = _http_date(expires)
    if expires_at is None:
        return 0  # invalid Expires is treated as already expired
    if date is None:
        return 0
    return max(0, int(expires_at - date))


def _lifetime_from_directive(cc: CacheControl, name: str) -> int:
    if cc.is_malformed(name):
        return 0
    value = cc.seconds(name)
    return 0 if value is None else value


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111, 4.2.3).

    A missing ``Date`` falls back to ``response_time``. A missing ``Age`` header
    counts as 0. A malformed ``Age`` header is treated as the maximum value so
    the response is never considered fresh on bad input.
    """
    if request_time is None:
        request_time = response_time
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    if age_header is None:
        age_value = 0
    else:
        try:
            age_value = parse_delta_seconds(age_header)
        except ValueError:
            age_value = MAX_DELTA_SECONDS
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return max(0, int(corrected_initial_age + resident_time))


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide``.

    ``action`` is one of:
    - ``store_fresh``: the stored response is fresh and may be served and kept.
    - ``serve_stale``: the response is stale but may be served while it is
      revalidated in the background (stale-while-revalidate window).
    - ``revalidate``: the origin must be contacted before the response is used.
    - ``bypass``: the response must not be stored or served from cache.
    """

    action: str
    freshness_lifetime: int
    current_age: int


STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"


def decide(
    request_headers: Mapping[str, str],
    response_headers: Mapping[str, str],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache should do with a stored response for a request.

    Precedence (first match wins):
    1. ``no-store`` on the request or response -> ``bypass``.
    2. A ``private`` response in a shared cache -> ``bypass``.
    3. Request ``no-cache`` -> ``revalidate``.
    4. Request ``max-age`` (malformed counts as 0) below the current age -> ``revalidate``.
    5. Response ``no-cache`` -> ``revalidate``.
    6. Fresh (age < lifetime) -> ``store_fresh``.
    7. Stale: ``must-revalidate`` -> ``revalidate``; within the
       ``stale-while-revalidate`` window -> ``serve_stale``; otherwise ``revalidate``.
    """
    req_cc = parse_cache_control(_header(request_headers, "Cache-Control"))
    resp_cc = parse_cache_control(_header(response_headers, "Cache-Control"))
    date = _http_date(_header(response_headers, "Date"))
    expires = _header(response_headers, "Expires")
    age_header = _header(response_headers, "Age")

    lifetime = freshness_lifetime(resp_cc, shared=shared, date=date if date is not None else response_time, expires=expires)
    age = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date,
        age_header=age_header,
    )

    def result(action: str) -> CacheDecision:
        return CacheDecision(action=action, freshness_lifetime=lifetime, current_age=age)

    if req_cc.no_store or resp_cc.no_store:
        return result(BYPASS)
    if shared and resp_cc.private:
        return result(BYPASS)
    if req_cc.no_cache:
        return result(REVALIDATE)
    if req_cc.has("max-age"):
        request_max_age = 0 if req_cc.is_malformed("max-age") else req_cc.seconds("max-age")
        if request_max_age is not None and age > request_max_age:
            return result(REVALIDATE)
    if resp_cc.no_cache:
        return result(REVALIDATE)
    if age < lifetime:
        return result(STORE_FRESH)
    if resp_cc.must_revalidate:
        return result(REVALIDATE)
    swr = 0
    if resp_cc.has("stale-while-revalidate") and not resp_cc.is_malformed("stale-while-revalidate"):
        swr = resp_cc.seconds("stale-while-revalidate") or 0
    if swr > 0 and age - lifetime <= swr:
        return result(SERVE_STALE)
    return result(REVALIDATE)

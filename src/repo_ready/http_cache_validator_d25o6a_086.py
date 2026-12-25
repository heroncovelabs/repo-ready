"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module is pure: every input (headers, timestamps, cache kind) is passed in
explicitly, so identical input always yields identical output.

Main entry points:

* :func:`parse_cache_control` turns a Cache-Control header value into a
  :class:`CacheControl` (directive names are case-insensitive).
* :func:`parse_delta_seconds` parses a non-negative integer age value.  Values
  above ``2**31`` are clamped to ``2**31`` (RFC 9111, 1.2.2).  Anything that is
  missing, negative or contains characters other than ``0``-``9`` (optionally
  wrapped in double quotes) is malformed and yields ``None``.
* :func:`freshness_lifetime` computes how long a response stays fresh.
* :func:`current_age` computes the age of a stored response.
* :func:`decide_cache_action` returns one of :data:`CACHE_ACTIONS`.

Malformed freshness directives count as stale: a malformed ``max-age`` gives a
lifetime of 0, and in a shared cache a malformed ``s-maxage`` gives 0 instead of
falling back to ``max-age``.  A private cache ignores ``s-maxage`` entirely.
A malformed ``Age`` header is treated as infinitely old.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Mapping, Optional

__all__ = [
    "CACHE_ACTIONS",
    "MAX_DELTA_SECONDS",
    "BYPASS",
    "CacheControl",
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

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
CACHE_ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# Directives whose value must be a delta-seconds integer.
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``directives`` maps lower-cased names to their unquoted value, or to
    ``None`` for bare directives such as ``no-cache``.  ``malformed`` holds the
    names of delta-seconds directives whose value was missing or invalid.
    """

    directives: Mapping[str, Optional[str]] = field(default_factory=dict)
    malformed: frozenset = frozenset()

    def has(self, name: str) -> bool:
        return name.lower() in self.directives

    def is_malformed(self, name: str) -> bool:
        return name.lower() in self.malformed

    def delta(self, name: str) -> Optional[int]:
        """Return the parsed delta-seconds value, or ``None`` if absent or malformed."""
        key = name.lower()
        if key not in self.directives or key in self.malformed:
            return None
        return parse_delta_seconds(self.directives[key])


def _split_directives(value: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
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


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            else:
                out.append(ch)
        return "".join(out)
    return raw


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value.  Never raises on bad input."""
    directives: dict[str, Optional[str]] = {}
    malformed: set[str] = set()
    if not value:
        return CacheControl()
    for part in _split_directives(str(value)):
        part = part.strip()
        if not part:
            continue
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if not sep:
            arg: Optional[str] = None
        else:
            arg = _unquote(raw.strip())
        if name in _DELTA_DIRECTIVES:
            if arg is None or parse_delta_seconds(arg) is None:
                malformed.add(name)
        if name in directives:
            # Conflicting repeats of a delta-seconds directive are malformed.
            if name in _DELTA_DIRECTIVES and directives[name] != arg:
                malformed.add(name)
            continue
        directives[name] = arg
    return CacheControl(directives=directives, malformed=frozenset(malformed))


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value.

    Returns ``None`` when ``raw`` is missing, empty, negative, or contains any
    character other than ``0``-``9`` (surrounding double quotes are allowed).
    Values above ``2**31`` are clamped to ``2**31``.
    """
    if raw is None:
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not set(text) <= _DIGITS:
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_http_date(value: Optional[str]) -> Optional[float]:
    """Parse an HTTP-date into a POSIX timestamp, or ``None`` if invalid."""
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: Optional[str] = None,
    date: Optional[str] = None,
    response_time: float = 0.0,
) -> int:
    """Return the freshness lifetime of a response in whole seconds.

    Precedence: ``s-maxage`` (shared caches only), then ``max-age``, then
    ``Expires`` relative to ``Date`` (``response_time`` stands in for a missing
    Date).  A response with none of these has lifetime 0.  Malformed values
    yield 0 and do not fall back to a lower-precedence directive.
    """
    if shared:
        if response.is_malformed("s-maxage"):
            return 0
        smax = response.delta("s-maxage")
        if smax is not None:
            return smax
    if response.is_malformed("max-age"):
        return 0
    maxage = response.delta("max-age")
    if maxage is not None:
        return maxage
    if expires is None:
        return 0
    expires_at = parse_http_date(expires)
    if expires_at is None:
        return 0
    date_at = parse_http_date(date)
    if date_at is None:
        date_at = response_time
    return max(0, int(math.floor(expires_at - date_at)))


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[str] = None,
    age: Optional[str] = None,
) -> float:
    """Return the current age of a stored response (RFC 9111, 4.2.3).

    ``request_time``, ``response_time`` and ``now`` are POSIX timestamps.  A
    missing or invalid ``Date`` uses ``response_time``.  A malformed ``Age``
    header makes the response infinitely old, so it is never served fresh.
    """
    date_at = parse_http_date(date)
    if date_at is None:
        date_at = response_time
    apparent_age = max(0.0, response_time - date_at)

    response_delay = max(0.0, response_time - request_time)
    if age is None:
        age_value: float = 0.0
    else:
        parsed_age = parse_delta_seconds(age)
        age_value = math.inf if parsed_age is None else float(parsed_age)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)

    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    *,
    request: CacheControl,
    response: CacheControl,
    shared: bool,
    freshness: float,
    age: float,
    stored: bool = True,
) -> str:
    """Decide what a cache does with a response.

    * ``bypass``: the response may not be used or stored (``no-store`` on either
      side, a ``private`` response in a shared cache, or a new response that is
      not fresh and so is not worth storing).
    * ``store_fresh``: store the response (when ``stored`` is False) or serve the
      stored response directly because it is fresh.
    * ``serve_stale``: the response is stale, but within its
      ``stale-while-revalidate`` window, so it may be served while it is
      revalidated in the background.
    * ``revalidate``: the response must be validated with the origin before use.

    ``freshness`` and ``age`` are seconds, typically from
    :func:`freshness_lifetime` and :func:`current_age`.  ``stored`` is False
    when no cached entry exists yet and ``response`` was just received.
    """
    if request.has("no-store") or response.has("no-store"):
        return BYPASS
    if shared and response.has("private"):
        return BYPASS

    if not stored:
        if freshness > 0 and not response.has("no-cache"):
            return STORE_FRESH
        return BYPASS

    if request.has("no-cache") or response.has("no-cache"):
        return REVALIDATE

    if request.has("max-age"):
        req_max = request.delta("max-age")
        if req_max is None or age > req_max:
            return REVALIDATE

    if age < freshness:
        return STORE_FRESH

    if response.has("must-revalidate"):
        return REVALIDATE

    stale_by = age - freshness
    swr = response.delta("stale-while-revalidate") or 0
    if swr > 0 and stale_by < swr:
        return SERVE_STALE
    return REVALIDATE

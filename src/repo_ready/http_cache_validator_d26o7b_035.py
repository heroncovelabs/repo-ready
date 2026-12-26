"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

The module is pure: callers pass header values and clock readings in, and get
a deterministic ``CacheDecision`` back. Nothing here performs I/O.

Malformed numeric directives (missing value, negative, or anything other than
ASCII digits, optionally wrapped in double quotes) never raise. They are
recorded in ``CacheControl.malformed`` and handled conservatively:

* a malformed ``max-age`` or ``s-maxage`` gives a freshness lifetime of 0;
* in a shared cache a malformed ``s-maxage`` does not fall back to
  ``max-age``; the response is stale;
* a private cache ignores ``s-maxage`` whether or not it is well formed;
* a malformed ``Age`` header is treated as saturated, so the response is stale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

# RFC 9111 section 1.2.2: delta-seconds above 2**31 are clamped to 2**31.
DELTA_SECONDS_CAP = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DIGITS = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "private",
    "public",
    "immutable",
    "must-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives. Names are lowercase; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    action: str  # one of STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS
    reason: str
    freshness_lifetime: float
    current_age: float


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return the integer value of a delta-seconds token, or None if malformed."""
    if raw is None:
        return None
    token = raw.strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]
    if not _DIGITS.fullmatch(token):
        return None
    return min(int(token), DELTA_SECONDS_CAP)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value. Directive names are case-insensitive.

    ``None`` or an empty string yields no directives. The function never raises.
    """
    if not value:
        return CacheControl()

    numeric: dict[str, list[str | None]] = {name: [] for name in _NUMERIC_DIRECTIVES}
    flags: set[str] = set()
    malformed: set[str] = set()

    for part in _split_directives(value):
        name, sep, arg = part.partition("=")
        name = name.strip().lower()
        if sep:
            arg = arg.strip()
        if name in numeric:
            numeric[name].append(arg if sep else None)
        elif name in _FLAG_DIRECTIVES:
            # Flags may carry a quoted field-name list (for example no-cache="Set-Cookie").
            flags.add(name)
        # Unknown extension directives are ignored, as RFC 9111 section 5.2.3 requires.

    resolved: dict[str, int | None] = {}
    for name, raws in numeric.items():
        if not raws:
            resolved[name] = None
            continue
        values = [_parse_delta_seconds(raw) for raw in raws]
        if any(v is None for v in values) or len(set(values)) > 1:
            # Missing, malformed, or conflicting duplicate values make the directive invalid.
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = values[0]

    return CacheControl(
        max_age=resolved["max-age"],
        s_maxage=resolved["s-maxage"],
        stale_while_revalidate=resolved["stale-while-revalidate"],
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        malformed=frozenset(malformed),
    )


def parse_http_date(value: str | None) -> float | None:
    """Parse an HTTP-date into a POSIX timestamp, or None if absent or invalid."""
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def parse_age_header(value: str | None) -> int | None:
    """Parse the Age header. Returns None when absent; malformed values are reported as the cap."""
    if value is None:
        return None
    parsed = _parse_delta_seconds(value)
    return DELTA_SECONDS_CAP if parsed is None else parsed


def freshness_lifetime(
    control: CacheControl,
    *,
    shared: bool,
    date_header: str | None = None,
    expires_header: str | None = None,
    response_time: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds for a response.

    Precedence: a shared cache uses ``s-maxage`` first; then ``max-age``; then
    ``Expires`` minus ``Date``. A malformed ``s-maxage`` in a shared cache yields 0
    and does not fall back to ``max-age``. A private cache ignores ``s-maxage``.
    """
    if shared and "s-maxage" in control.malformed:
        return 0.0
    if shared and control.s_maxage is not None:
        return float(control.s_maxage)
    if "max-age" in control.malformed:
        return 0.0
    if control.max_age is not None:
        return float(control.max_age)

    expires = parse_http_date(expires_header)
    if expires_header is not None and expires is None:
        # An invalid Expires value means the response is already expired (RFC 9111 section 5.3).
        return 0.0
    if expires is None:
        return 0.0
    date = parse_http_date(date_header)
    if date is None:
        date = response_time
    if date is None:
        return 0.0
    return max(0.0, expires - date)


def current_age(
    *,
    date_header: str | None,
    age_header: str | None,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Compute the current age per RFC 9111 section 4.2.3."""
    date_value = parse_http_date(date_header)
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    age_value = parse_age_header(age_header) or 0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    *,
    request_cache_control: str | None,
    response_cache_control: str | None,
    shared: bool,
    lifetime: float,
    age: float,
    response_control: CacheControl | None = None,
    request_control: CacheControl | None = None,
) -> CacheDecision:
    """Decide what a cache does with a response it holds or has just received.

    Actions:
      * ``bypass``: do not store or serve from cache (no-store, or private in a shared cache).
      * ``revalidate``: must contact the origin before use (no-cache, or stale without a permitted stale window).
      * ``serve_stale``: serve a stale response while revalidating in the background (stale-while-revalidate).
      * ``store_fresh``: store and serve as fresh (the response is within its lifetime).

    ``no-store`` on either side always wins over every other directive.
    """
    req = request_control or parse_cache_control(request_cache_control)
    resp = response_control or parse_cache_control(response_cache_control)
    swr = resp.stale_while_revalidate

    if req.no_store:
        return CacheDecision(BYPASS, "request no-store", lifetime, age)
    if resp.no_store:
        return CacheDecision(BYPASS, "response no-store", lifetime, age)
    if shared and resp.private:
        return CacheDecision(BYPASS, "private response in shared cache", lifetime, age)

    if resp.no_cache:
        return CacheDecision(REVALIDATE, "response no-cache", lifetime, age)
    if req.no_cache:
        return CacheDecision(REVALIDATE, "request no-cache", lifetime, age)

    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh", lifetime, age)

    staleness = age - lifetime
    if resp.must_revalidate:
        return CacheDecision(REVALIDATE, "stale and must-revalidate", lifetime, age)
    if swr is not None and staleness <= swr:
        return CacheDecision(SERVE_STALE, "stale within stale-while-revalidate window", lifetime, age)
    return CacheDecision(REVALIDATE, "stale", lifetime, age)


def evaluate(
    *,
    request_cache_control: str | None,
    response_cache_control: str | None,
    shared: bool,
    date_header: str | None = None,
    expires_header: str | None = None,
    age_header: str | None = None,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Compute lifetime and age from headers and clocks, then decide the cache action."""
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(
        resp,
        shared=shared,
        date_header=date_header,
        expires_header=expires_header,
        response_time=response_time,
    )
    age = current_age(
        date_header=date_header,
        age_header=age_header,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )
    return decide(
        request_cache_control=request_cache_control,
        response_cache_control=response_cache_control,
        shared=shared,
        lifetime=lifetime,
        age=age,
        response_control=resp,
    )

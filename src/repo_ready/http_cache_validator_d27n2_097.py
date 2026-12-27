"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure functions only: no I/O, no clocks (callers pass timestamps in).
Times are epoch seconds (int or float). Malformed directives never raise;
they are recorded on the parsed result so the decision engine can treat
the response conservatively.
"""

from __future__ import annotations

import email.utils
from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

# RFC 9111 1.2.2: delta-seconds above 2**31 are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"
ACTIONS = (ACTION_STORE_FRESH, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_BYPASS)


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value (digits only, optionally quoted).

    Returns the integer (clamped to 2**31) or None when malformed: missing,
    empty, negative, signed, or containing anything but the digits 0-9.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    if len(text) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> Iterable[str]:
    """Split on commas that are not inside a quoted-string."""
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
        if ch == "," and not in_quotes:
            yield "".join(buf)
            buf = []
            continue
        buf.append(ch)
    yield "".join(buf)


@dataclass
class CacheControl:
    max_age: Optional[int] = None
    max_age_malformed: bool = False
    s_maxage: Optional[int] = None
    s_maxage_malformed: bool = False
    stale_while_revalidate: Optional[int] = None
    stale_while_revalidate_malformed: bool = False
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    unknown: set = field(default_factory=set)


def parse_cache_control(header: Union[None, str, Iterable[str]]) -> CacheControl:
    """Parse one or more Cache-Control header values. Names are case-insensitive.

    Repeated max-age / s-maxage / stale-while-revalidate with differing or
    invalid values are treated as malformed (RFC 9111 4.2.1).
    """
    cc = CacheControl()
    if header is None:
        return cc
    if isinstance(header, str):
        header = [header]
    seen: dict[str, list[str]] = {}
    for line in header:
        for raw in _split_directives(line):
            item = raw.strip()
            if not item:
                continue
            name, sep, value = item.partition("=")
            name = name.strip().lower()
            value = value.strip() if sep else None
            if value is not None and not value:
                value = None  # "name=" is a missing value
            seen.setdefault(name, []).append(value if value is not None else "")
            if name in ("no-cache", "private"):
                # Optional field-name argument is ignored; directive applies.
                if name == "no-cache":
                    cc.no_cache = True
                else:
                    cc.private = True
            elif name == "no-store":
                cc.no_store = True
            elif name == "must-revalidate":
                cc.must_revalidate = True
            elif name == "immutable":
                cc.immutable = True
            elif name == "public":
                cc.public = True
            elif name not in ("max-age", "s-maxage", "stale-while-revalidate"):
                cc.unknown.add(name)

    def numeric(name: str) -> tuple[Optional[int], bool]:
        values = seen.get(name)
        if not values:
            return None, False
        parsed = {parse_delta_seconds(v) for v in values}
        if len(parsed) != 1 or None in parsed:
            return None, True
        return parsed.pop(), False

    cc.max_age, cc.max_age_malformed = numeric("max-age")
    cc.s_maxage, cc.s_maxage_malformed = numeric("s-maxage")
    cc.stale_while_revalidate, cc.stale_while_revalidate_malformed = numeric(
        "stale-while-revalidate"
    )
    return cc


def parse_age(value: Optional[str]) -> tuple[int, bool]:
    """Return (age_seconds, malformed) for an Age header. Absent means 0, not malformed."""
    if value is None:
        return 0, False
    parsed = parse_delta_seconds(value)
    if parsed is None:
        return 0, True
    return parsed, False


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer s-maxage; a malformed s-maxage yields 0 and does
    NOT fall back to max-age. Private caches ignore s-maxage entirely.
    Malformed max-age yields 0. No explicit lifetime yields 0.
    """
    if shared:
        if cc.s_maxage_malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if cc.max_age_malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def parse_http_date(value: Optional[str]) -> Optional[float]:
    """Parse an HTTP-date into epoch seconds; None if absent or invalid."""
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def current_age(
    *,
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Current age per RFC 9111 4.2.3."""
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def decide(
    *,
    request: Union[None, str, CacheControl],
    response: Union[None, str, CacheControl],
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[str] = None,
    age: Optional[str] = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response for a request.

    `request` / `response` may be raw Cache-Control header values or parsed
    CacheControl objects. `date` and `age` are the raw response header values.
    """
    req = request if isinstance(request, CacheControl) else parse_cache_control(request)
    resp = response if isinstance(response, CacheControl) else parse_cache_control(response)

    if req.no_store:
        return CacheDecision(ACTION_BYPASS, "request no-store", 0, 0.0)
    if resp.no_store:
        return CacheDecision(ACTION_BYPASS, "response no-store", 0, 0.0)
    if shared and resp.private:
        return CacheDecision(ACTION_BYPASS, "private response in shared cache", 0, 0.0)

    lifetime = freshness_lifetime(resp, shared=shared)

    age_value, age_malformed = parse_age(age)
    if age_malformed:
        return CacheDecision(ACTION_REVALIDATE, "malformed Age", lifetime, 0.0)
    date_value = parse_http_date(date)
    if date_value is None:
        date_value = response_time
    cur = current_age(
        age_value=age_value,
        date_value=date_value,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    if resp.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "response no-cache", lifetime, cur)
    if req.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "request no-cache", lifetime, cur)
    if req.max_age_malformed:
        return CacheDecision(ACTION_REVALIDATE, "malformed request max-age", lifetime, cur)
    if req.max_age is not None and cur > req.max_age:
        return CacheDecision(ACTION_REVALIDATE, "request max-age exceeded", lifetime, cur)

    if cur < lifetime:
        return CacheDecision(ACTION_STORE_FRESH, "fresh", lifetime, cur)

    swr = resp.stale_while_revalidate or 0
    stale_by = cur - lifetime
    if (
        swr > 0
        and not resp.must_revalidate
        and not resp.stale_while_revalidate_malformed
        and stale_by <= swr
    ):
        return CacheDecision(ACTION_SERVE_STALE, "within stale-while-revalidate", lifetime, cur)
    return CacheDecision(ACTION_REVALIDATE, "stale", lifetime, cur)

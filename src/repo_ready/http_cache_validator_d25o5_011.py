"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into a :class:`CacheControl`.
Directive names are case-insensitive, quoted values are unquoted, and
malformed delta-seconds (negative, non-integer, empty) are ignored and
recorded in ``CacheControl.errors`` instead of raising.

``freshness_lifetime``, ``current_age`` and ``decide`` compute the lifetime,
age and a deterministic action: ``store_fresh``, ``revalidate``,
``serve_stale`` or ``bypass``.  Shared caches honour ``s-maxage`` over
``max-age`` and never store ``private`` responses.  Only the standard library
is used and no clock is read: callers pass explicit times.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "CacheControl",
    "Decision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public",
                    "must-revalidate", "proxy-revalidate", "only-if-cached", "no-transform")
# Practical cap so absurd values cannot overflow downstream arithmetic.
MAX_DELTA = 2**31


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    no_transform: bool = False
    extensions: dict = field(default_factory=dict)
    errors: tuple = ()


def _split(header: str) -> list[str]:
    parts, cur, quoted, escaped = [], [], False, False
    for ch in header:
        if quoted:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            cur.append(ch)
        elif ch == ",":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        out, esc = [], False
        for ch in value[1:-1]:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                esc = True
            else:
                out.append(ch)
        return "".join(out)
    return value


def _delta(value: str | None) -> int | None:
    if value is None:
        return None
    value = _unquote(value)
    if not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), MAX_DELTA)


def parse_cache_control(header) -> CacheControl:
    """Parse a Cache-Control value (``str``, list of ``str`` or ``None``)."""
    if header is None:
        return CacheControl()
    if isinstance(header, (list, tuple)):
        header = ",".join(str(h) for h in header)
    elif isinstance(header, bytes):
        header = header.decode("latin-1")
    elif not isinstance(header, str):
        return CacheControl(errors=("header is not a string",))
    values: dict = {}
    extensions: dict = {}
    errors: list[str] = []
    for raw in _split(header):
        token = raw.strip()
        if not token:
            continue
        name, eq, val = token.partition("=")
        name = name.strip().lower()
        if not name:
            errors.append(f"empty directive name: {token!r}")
            continue
        if name in _SECONDS_DIRECTIVES:
            seconds = _delta(val if eq else None)
            if seconds is None:
                errors.append(f"invalid {name} value: {val.strip()!r}")
            elif name not in values:  # first occurrence wins
                values[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[name] = True
        else:
            extensions.setdefault(name, _unquote(val) if eq else None)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        max_stale=values.get("max-stale"),
        min_fresh=values.get("min-fresh"),
        no_cache=values.get("no-cache", False),
        no_store=values.get("no-store", False),
        immutable=values.get("immutable", False),
        private=values.get("private", False),
        public=values.get("public", False),
        must_revalidate=values.get("must-revalidate", False),
        proxy_revalidate=values.get("proxy-revalidate", False),
        only_if_cached=values.get("only-if-cached", False),
        no_transform=values.get("no-transform", False),
        extensions=extensions,
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, shared: bool = True,
                       heuristic: int | None = None) -> int:
    """Seconds the response stays fresh; ``s-maxage`` overrides for shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return max(0, heuristic or 0)


def current_age(age_header=None, age_value: int = 0, response_time: float = 0,
                request_time: float = 0, now: float = 0, date_value: float | None = None) -> int:
    """RFC 9111 section 4.2.3 age calculation (all values in seconds).

    ``age_header`` is the raw ``Age`` field; malformed values count as 0.
    """
    age = _delta(str(age_header)) if age_header is not None else None
    age = age if age is not None else max(0, int(age_value or 0))
    apparent = max(0.0, response_time - date_value) if date_value is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial = max(apparent, age + response_delay)
    resident = max(0.0, now - response_time)
    return int(corrected_initial + resident)


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    lifetime: int = 0
    age: int = 0


def decide(response_header, age: int = 0, shared: bool = True, request_header=None,
           heuristic: int | None = None) -> Decision:
    """Pick a cache action for a stored response of the given ``age`` seconds."""
    resp = response_header if isinstance(response_header, CacheControl) \
        else parse_cache_control(response_header)
    req = request_header if isinstance(request_header, CacheControl) \
        else parse_cache_control(request_header)
    age = max(0, int(age))
    lifetime = freshness_lifetime(resp, shared, heuristic)

    def out(action: str, reason: str) -> Decision:
        return Decision(action, reason, lifetime, age)

    if resp.no_store or req.no_store:
        return out(BYPASS, "no-store")
    if shared and resp.private:
        return out(BYPASS, "private response in shared cache")
    if req.no_cache:
        return out(REVALIDATE, "request no-cache")
    if resp.no_cache:
        return out(REVALIDATE, "response no-cache")
    if resp.immutable and age < lifetime:
        return out(STORE_FRESH, "immutable and fresh")
    if req.max_age is not None and age > req.max_age:
        return out(REVALIDATE, "older than request max-age")
    remaining = lifetime - age
    if remaining > 0 and (req.min_fresh is None or remaining >= req.min_fresh):
        return out(STORE_FRESH, "fresh")
    if remaining > 0:
        return out(REVALIDATE, "fresh time below request min-fresh")
    staleness = age - lifetime
    strict = resp.must_revalidate or (shared and resp.proxy_revalidate)
    if not strict:
        swr = resp.stale_while_revalidate
        if swr is not None and staleness < swr:
            return out(SERVE_STALE, "within stale-while-revalidate")
        if req.max_stale is not None and staleness <= req.max_stale:
            return out(SERVE_STALE, "within request max-stale")
    return out(REVALIDATE, "stale")

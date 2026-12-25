"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a header value into a ``CacheControl`` (names are
case-insensitive; malformed delta-seconds are recorded in ``errors`` and
ignored, never raised).  ``freshness_lifetime`` and ``current_age`` compute the
RFC 9111 values and ``decide`` returns one of ``store_fresh``, ``revalidate``,
``serve_stale`` or ``bypass``.  All functions are pure and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    extensions: dict[str, str | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _split(value: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quoted = False
    escaped = False
    for ch in value:
        if escaped:
            buf.append(ch)
            escaped = False
        elif quoted and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            buf.append(ch)
            quoted = not quoted
        elif ch == "," and not quoted:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _delta_seconds(raw: str | None) -> int | None:
    if raw is None:
        return None
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not raw.isascii() or not raw.isdigit():
        return None
    return int(raw)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value without ever raising."""
    cc = CacheControl()
    if not isinstance(value, str):
        return cc
    for part in _split(value):
        name, sep, arg = part.partition("=")
        name = name.strip().lower()
        arg_v = arg.strip() if sep else None
        if not name:
            continue
        if name in _SECONDS_DIRECTIVES:
            seconds = _delta_seconds(arg_v)
            if seconds is None:
                cc.errors.append(f"invalid {name}: {arg_v!r}")
                continue
            attr = name.replace("-", "_")
            if getattr(cc, attr) is None:  # first occurrence wins
                setattr(cc, attr, seconds)
        elif name in _FLAG_DIRECTIVES:
            setattr(cc, name.replace("-", "_"), True)
        else:
            cc.extensions[name] = arg_v
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = False) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age for shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    age_header: str | int | None = None,
    *,
    now: float | None = None,
    stored_at: float | None = None,
) -> int:
    """Current age: the Age header value plus time resident in the cache.

    A negative or non-integer ``Age`` is treated as 0.
    """
    base = 0
    if isinstance(age_header, bool):
        base = 0
    elif isinstance(age_header, int):
        base = max(age_header, 0)
    elif isinstance(age_header, str):
        parsed = _delta_seconds(age_header)
        base = parsed if parsed is not None else 0
    resident = 0
    if now is not None and stored_at is not None:
        resident = max(int(now - stored_at), 0)
    return base + resident


def decide(
    response_cc: str | CacheControl | None,
    age: int = 0,
    *,
    request_cc: str | CacheControl | None = None,
    shared: bool = False,
) -> str:
    """Return the cache action for a stored response of the given ``age``."""
    resp = response_cc if isinstance(response_cc, CacheControl) else parse_cache_control(response_cc)
    req = request_cc if isinstance(request_cc, CacheControl) else parse_cache_control(request_cc)
    if not isinstance(age, int) or isinstance(age, bool) or age < 0:
        age = 0

    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None:
        lifetime = min(lifetime, req.max_age)
    if age < lifetime:
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return SERVE_STALE
    return REVALIDATE

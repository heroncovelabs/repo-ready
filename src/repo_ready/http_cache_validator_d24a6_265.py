"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` parses a header value case-insensitively into a
:class:`CacheControl`.  Malformed delta-seconds (negative, non-integer) are
ignored and recorded in ``errors`` instead of raising.  ``decide`` combines
the response and request directives into one of the deterministic actions
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.  Only the
standard library is used.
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

_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh")
_FLAGS = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
    "only-if-cached",
    "no-transform",
)


@dataclass
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    max_stale_any: bool = False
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
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    lifetime: int
    age: int


def _split(value: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quoted = False
    escaped = False
    for ch in value:
        if escaped:
            cur.append(ch)
            escaped = False
        elif quoted and ch == "\\":
            cur.append(ch)
            escaped = True
        elif ch == '"':
            quoted = not quoted
            cur.append(ch)
        elif ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _delta(raw: str) -> int:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not raw or not raw.isascii() or not raw.isdigit():
        raise ValueError(raw)
    return int(raw)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises."""
    cc = CacheControl()
    if not isinstance(value, str):
        return cc
    seen: set[str] = set()
    for part in _split(value):
        part = part.strip()
        if not part:
            continue
        name, eq, arg = part.partition("=")
        name = name.strip().lower()
        if name in _SECONDS:
            if not eq:
                if name == "max-stale":
                    cc.max_stale_any = True
                else:
                    cc.errors.append(f"{name}: missing value")
                continue
            try:
                n = _delta(arg)
            except ValueError:
                cc.errors.append(f"{name}: invalid delta-seconds {arg.strip()!r}")
                continue
            if name not in seen:  # first valid occurrence wins
                seen.add(name)
                setattr(cc, name.replace("-", "_"), n)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
    return cc


def freshness_lifetime(
    response: CacheControl, shared: bool = False, expires_in: int | None = None
) -> int:
    """Seconds the response stays fresh (0 when unknown)."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_in is not None:
        return max(0, int(expires_in))
    return 0


def current_age(
    age_header: str | int | None = None, now: float = 0.0, stored_at: float = 0.0
) -> int:
    """Age header value (ignored when malformed) plus time resident in cache."""
    base = 0
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        base = max(0, age_header)
    elif isinstance(age_header, str):
        try:
            base = _delta(age_header)
        except ValueError:
            base = 0
    return base + max(0, int(now - stored_at))


def decide(
    response_cc: str | CacheControl | None,
    request_cc: str | CacheControl | None = None,
    *,
    shared: bool = False,
    age: int = 0,
    expires_in: int | None = None,
) -> Decision:
    """Return the cache action for a stored response."""
    resp = (
        response_cc
        if isinstance(response_cc, CacheControl)
        else parse_cache_control(response_cc)
    )
    req = (
        request_cc
        if isinstance(request_cc, CacheControl)
        else parse_cache_control(request_cc)
    )
    age = max(0, int(age))
    life = freshness_lifetime(resp, shared, expires_in)

    def out(action: str, reason: str) -> Decision:
        return Decision(action, reason, life, age)

    if resp.no_store or req.no_store:
        return out(BYPASS, "no-store")
    if shared and resp.private:
        return out(BYPASS, "private response in shared cache")
    if resp.no_cache or req.no_cache:
        return out(REVALIDATE, "no-cache")
    if req.max_age is not None and age > req.max_age:
        return out(REVALIDATE, "request max-age exceeded")

    if resp.immutable and age < life:
        return out(STORE_FRESH, "immutable and fresh")
    if age + (req.min_fresh or 0) < life:
        return out(STORE_FRESH, "fresh")

    staleness = age - life
    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return out(REVALIDATE, "stale and must-revalidate")
    swr = resp.stale_while_revalidate
    if swr is not None and staleness <= swr:
        return out(SERVE_STALE, "within stale-while-revalidate")
    if resp.max_stale_any is False and req.max_stale_any is False and req.max_stale is None:
        return out(REVALIDATE, "stale")
    if req.max_stale_any or (req.max_stale is not None and staleness <= req.max_stale):
        return out(SERVE_STALE, "within request max-stale")
    return out(REVALIDATE, "stale")

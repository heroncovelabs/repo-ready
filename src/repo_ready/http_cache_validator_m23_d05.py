"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_INT_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = field(default_factory=tuple)


def _split(value: str) -> list[str]:
    parts, cur, quoted = [], [], False
    for ch in value:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _parse_delta(raw: str) -> int | None:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    return int(raw)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header; malformed directives are recorded, not raised."""
    if not isinstance(header, str):
        return CacheControl()
    ints: dict[str, int] = {}
    flags: dict[str, bool] = {}
    errors: list[str] = []
    for part in _split(header):
        name, sep, val = part.partition("=")
        name = name.strip().lower()
        if name in _INT_DIRECTIVES:
            parsed = _parse_delta(val) if sep else None
            if parsed is None:
                errors.append(f"invalid {name}: {val.strip()!r}")
            elif name not in ints:
                ints[name] = parsed
        elif name in _FLAGS:
            flags[name] = True
    return CacheControl(
        max_age=ints.get("max-age"),
        s_maxage=ints.get("s-maxage"),
        stale_while_revalidate=ints.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        errors=tuple(errors),
    )


def freshness_lifetime(cc: CacheControl, shared: bool = False) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age for shared caches."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    age_header: int | str | None = None,
    response_time: float = 0,
    now: float = 0,
    date_value: float | None = None,
) -> int:
    """Corrected age: max(apparent, Age header) plus resident time."""
    age = 0
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        age = max(age_header, 0)
    elif isinstance(age_header, str):
        age = _parse_delta(age_header) or 0
    apparent = 0.0
    if date_value is not None:
        apparent = max(0.0, response_time - date_value)
    initial = max(apparent, float(age))
    return int(initial + max(0.0, now - response_time))


def decide(
    response_cache_control: str | None,
    age: int = 0,
    shared: bool = False,
    request_cache_control: str | None = None,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale or bypass."""
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    age = max(int(age), 0)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    if resp.errors:
        return REVALIDATE
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None and not resp.immutable:
        lifetime = min(lifetime, req.max_age)
    if age < lifetime:
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return SERVE_STALE
    return REVALIDATE

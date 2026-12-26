"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl`. Directive names are case-insensitive and values may be
quoted strings. Delta-seconds values are digits only; anything missing,
negative or otherwise non-numeric is recorded as *malformed* rather than
raising, and values above ``2**31`` are clamped to ``2**31`` (RFC 9111 1.2.2).

``freshness_lifetime`` applies the shared/private distinction: a shared cache
uses ``s-maxage`` in preference to ``max-age`` and a malformed ``s-maxage``
yields a lifetime of zero (no fallback to ``max-age``), while a private cache
ignores ``s-maxage`` entirely.

``decide_action`` returns one of the :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused (``no-store`` on either
  side takes precedence over everything else, and a shared cache must not
  store ``private`` responses);
- ``store_fresh``: the stored response is fresh for this request and can be
  served from the cache;
- ``serve_stale``: the response is stale but ``stale-while-revalidate`` allows
  serving it while revalidating in the background;
- ``revalidate``: the cache must revalidate with the origin before use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_DELTA_SECONDS = 2**31

ACTION_BYPASS = "bypass"
ACTION_STORE_FRESH = "store_fresh"
ACTION_SERVE_STALE = "serve_stale"
ACTION_REVALIDATE = "revalidate"
ACTIONS = (ACTION_BYPASS, ACTION_STORE_FRESH, ACTION_SERVE_STALE, ACTION_REVALIDATE)

_DIGITS = frozenset("0123456789")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the (lower-case) names of delta-seconds directives
    whose value was missing, negative or non-numeric, or that were repeated
    with conflicting values. Such a directive's value field is ``None``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


def _unquote(value: str) -> str | None:
    """Return the unquoted value, or ``None`` if the quoting is unbalanced."""
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                return None
            else:
                out.append(ch)
        return None if escaped else "".join(out)
    if '"' in value:
        return None
    return value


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
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
            if ch == '"':
                in_quotes = True
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value (digits only, optionally quoted).

    Returns ``None`` when the value is missing, empty, negative, or contains
    anything other than ASCII digits. Values above ``2**31`` are clamped.
    """
    if value is None:
        return None
    text = _unquote(value.strip())
    if not text or not set(text) <= _DIGITS:
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value. Never raises on bad input."""
    if not header:
        return CacheControl()

    deltas: dict[str, list[int | None]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags: set[str] = set()
    malformed: set[str] = set()

    for part in _split_directives(header):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            value = parse_delta_seconds(raw_value) if sep else None
            deltas[name].append(value)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    resolved: dict[str, int | None] = {}
    for name in _DELTA_DIRECTIVES:
        seen = deltas[name]
        if not seen:
            resolved[name] = None
        elif any(v is None for v in seen) or len(set(seen)) > 1:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = seen[0]

    return CacheControl(
        max_age=resolved["max-age"],
        s_maxage=resolved["s-maxage"],
        stale_while_revalidate=resolved["stale-while-revalidate"],
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A malformed ``max-age`` or ``s-maxage`` (in the cache kind that uses it)
    gives zero. In a shared cache ``s-maxage`` overrides ``max-age``; a private
    cache ignores ``s-maxage``. Responses without a usable directive have zero
    lifetime, since no other freshness source is modelled here.
    """
    if shared:
        if response.is_malformed("s-maxage"):
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if response.is_malformed("max-age"):
        return 0
    return response.max_age or 0


def current_age(age_header: str | None, resident_seconds: int = 0) -> int:
    """Return the current age: the ``Age`` header plus time held in the cache.

    A missing ``Age`` header counts as zero. A malformed one is treated as
    ``2**31`` so the response is considered stale rather than trusted.
    """
    resident = max(0, int(resident_seconds))
    if age_header is None or not age_header.strip():
        initial = 0
    else:
        parsed = parse_delta_seconds(age_header)
        initial = MAX_DELTA_SECONDS if parsed is None else parsed
    return initial + resident


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    current_age: int,
    shared: bool,
) -> str:
    """Decide what a cache does with a stored response for a request.

    ``request`` and ``response`` are parsed ``Cache-Control`` values;
    ``current_age`` is the age in seconds from :func:`current_age`.
    """
    if request.no_store or response.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS

    if request.is_malformed("max-age"):
        return ACTION_REVALIDATE
    if request.no_cache or response.no_cache:
        return ACTION_REVALIDATE
    if request.max_age is not None and current_age > request.max_age:
        return ACTION_REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if current_age < lifetime:
        return ACTION_STORE_FRESH

    if (
        not response.must_revalidate
        and not response.is_malformed("stale-while-revalidate")
        and response.stale_while_revalidate
        and current_age - lifetime < response.stale_while_revalidate
    ):
        return ACTION_SERVE_STALE

    return ACTION_REVALIDATE

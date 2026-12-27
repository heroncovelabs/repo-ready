"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively.  Delta-second directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) accept only the digits ``0``-``9``, optionally
wrapped in double quotes.  Values above ``2**31`` count as ``2**31``.  Any
other value (missing, negative, non-integer) is recorded in
:attr:`CacheControl.malformed` and never raises.

``decide`` maps the parsed request and response directives, the cache type
and the current age onto one of four deterministic actions:

``bypass``
    Do not use or store the response (``no-store`` on either side, or a
    ``private`` response seen by a shared cache).
``store_fresh``
    The stored response is fresh and may be served without revalidation.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window,
    so it may be served while a background revalidation runs.
``revalidate``
    The response must be validated with the origin before it is used.

Malformed freshness directives fail closed: a malformed ``max-age`` gives a
freshness lifetime of zero, and in a shared cache a malformed ``s-maxage``
does not fall back to ``max-age``.  A malformed ``Age`` header counts as
``2**31`` seconds, so the response is treated as stale.  A private cache
ignores ``s-maxage`` whether it is well formed or not.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "AGE_CAP",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

AGE_CAP = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "immutable", "private", "public"}
)
_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-second fields are ``None`` when absent or malformed; malformed
    directive names are listed in ``malformed``.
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
    malformed: tuple[str, ...] = field(default=())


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
            buf.append(ch)
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def parse_delta_seconds(value: object) -> int | None:
    """Return the delta-seconds value, capped at ``AGE_CAP``, or ``None``.

    Accepts ``0``-``9`` digits only, optionally inside double quotes.  Returns
    ``None`` for anything else, including signs, spaces, decimals, empty
    strings, and non-string input.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all(ch in _DIGITS for ch in text):
        return None
    return min(int(text), AGE_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises.

    Unknown directives are ignored.  Conflicting repeated delta-second
    directives are malformed.
    """
    if not isinstance(header, str) or not header.strip():
        return CacheControl()

    values: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []

    for raw in _split_directives(header):
        token = raw.strip()
        if not token:
            continue
        name, has_value, value = token.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not name:
            continue

        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(value) if has_value else None
            if parsed is None:
                if name not in malformed:
                    malformed.append(name)
                continue
            if name in values and values[name] != parsed:
                # Conflicting repeated values: the directive is invalid.
                values[name] = None
                if name not in malformed:
                    malformed.append(name)
                continue
            values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        # Unknown directives are ignored, as RFC 9111 section 5.2.3 permits.

    # A directive that ended up malformed must not keep a value.
    for name in malformed:
        values[name] = None

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache uses ``s-maxage`` when it is present and well formed.  A
    malformed ``s-maxage`` gives zero, with no fallback to ``max-age``.  A
    private cache ignores ``s-maxage`` entirely.  A malformed ``max-age``
    gives zero.  With no usable directive the lifetime is zero, since no
    heuristic freshness is computed.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds, following RFC 9111 section 4.2.3.

    Times are integer epoch seconds.  ``age_header`` is the raw ``Age`` field
    value.  A malformed ``Age`` value counts as ``AGE_CAP``, so the response
    is treated as stale.  Missing ``Age`` counts as zero.
    """
    if age_header is None:
        age_value = 0
    else:
        parsed = parse_delta_seconds(age_header)
        age_value = AGE_CAP if parsed is None else parsed

    apparent_age = 0
    if date_value is not None:
        apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def decide(
    request_cache_control: str | None,
    response_cache_control: str | None,
    *,
    shared: bool,
    current_age: int,
) -> CacheDecision:
    """Choose the cache action for a stored response.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response: ``bypass``.
    2. A ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. Age at or above the request ``max-age``: ``revalidate``.
    5. Fresh (age below the lifetime): ``store_fresh``.
    6. Stale, inside ``stale-while-revalidate``, and not
       ``must-revalidate``: ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = max(0, current_age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if req.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")

    if req.max_age is not None and age >= req.max_age:
        return result(ACTION_REVALIDATE, "request max-age exceeded")

    if age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")

    swr = resp.stale_while_revalidate or 0
    if swr > 0 and not resp.must_revalidate and age - lifetime < swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")

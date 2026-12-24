"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins (RFC 9111 section 4.2.1),
and delta-seconds arguments that are missing, negative or not integers are
never raised as errors: the directive is left unset and its name is recorded
in :attr:`CacheControl.malformed`.  Values beyond 2**31 are capped at
2147483648 as required by RFC 9111 section 1.2.2.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``decide_cache_action`` combines them into one of four actions:

- ``bypass``: the response must not be stored or reused (``no-store`` on
  either side, or a ``private`` response in a shared cache);
- ``revalidate``: the stored response must be validated with the origin
  (``no-cache``, a malformed freshness directive, a request ``max-age`` the
  response is older than, or a stale response with no usable grace period);
- ``serve_stale``: the response is stale but still inside its
  ``stale-while-revalidate`` window, so it may be served while a background
  revalidation runs;
- ``store_fresh``: the response is fresh and may be served from cache.

Only the Python standard library is used and every decision is a pure
function of its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are treated as 2**31.
MAX_DELTA_SECONDS = 2147483648

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "immutable",
        "must-revalidate",
        "no-cache",
        "no-store",
        "private",
        "proxy-revalidate",
        "public",
    }
)


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as RFC 9111 delta-seconds, or ``None`` if malformed.

    Only plain non-negative decimal integers (optionally quoted) are
    accepted; signs, fractions, whitespace inside the digits and empty
    values are all rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``malformed`` in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored, as RFC 9111 section 5.2.3 requires.
    """
    if not header:
        return CacheControl()
    seen: set[str] = set()
    values: dict[str, object] = {}
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(argument) if sep else None
            if seconds is None:
                malformed.append(name)
            else:
                values[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[name.replace("-", "_")] = True
    return CacheControl(**values, malformed=tuple(malformed))  # type: ignore[arg-type]


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def _has_malformed_lifetime(cc: CacheControl, *, shared: bool) -> bool:
    """Whether the directive that would set the lifetime is malformed."""
    if shared and cc.s_maxage is not None:
        return False
    if shared and "s-maxage" in cc.malformed:
        return True
    return cc.max_age is None and "max-age" in cc.malformed


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``; any cache then uses ``max-age`` and
    finally ``expires - date`` (both epoch seconds).  If the directive that
    would set the lifetime is malformed, the response is immediately stale.
    Without explicit freshness the lifetime is ``0``: no heuristic freshness
    is applied.
    """
    cc = _as_cache_control(response)
    if _has_malformed_lifetime(cc, shared=shared):
        return 0
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    if date is not None and expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age: int | str | None = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    Times are epoch seconds.  ``date`` defaults to ``response_time`` when
    the response had no ``Date`` header.  ``age`` is the ``Age`` header,
    either raw text or an integer; a malformed or negative value is ignored
    as if the header were absent.
    """
    age_value = parse_delta_seconds(str(age)) if age is not None else None
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action together with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def decide_cache_action(
    response: CacheControl | str | None,
    *,
    current_age: int,
    shared: bool,
    request: CacheControl | str | None = None,
    date: int | None = None,
    expires: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response.

    Rules are applied in a fixed order, so the first match wins:

    1. ``no-store`` on the request or response, or a ``private`` response in
       a shared cache, gives ``bypass``.
    2. A fresh ``immutable`` response gives ``store_fresh`` even when the
       request asks for ``no-cache`` or a smaller ``max-age`` (RFC 8246).
    3. Response ``no-cache``, request ``no-cache`` or a malformed response
       freshness directive gives ``revalidate``.
    4. A request ``max-age`` lower than ``current_age`` gives ``revalidate``.
    5. A fresh response gives ``store_fresh``.
    6. A stale response within ``stale-while-revalidate`` gives
       ``serve_stale`` unless ``must-revalidate`` (or, in a shared cache,
       ``proxy-revalidate`` or ``s-maxage``) forbids serving it stale.
    7. Anything else gives ``revalidate``.
    """
    if current_age < 0:
        raise ValueError("current_age must be non-negative")
    resp = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(resp, shared=shared, date=date, expires=expires)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    fresh = lifetime > current_age
    if resp.no_store or req.no_store:
        return decision(BYPASS, "no-store directive present")
    if shared and resp.private:
        return decision(BYPASS, "private response in a shared cache")
    if fresh and resp.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if resp.no_cache or req.no_cache:
        return decision(REVALIDATE, "no-cache directive present")
    if _has_malformed_lifetime(resp, shared=shared):
        return decision(REVALIDATE, "malformed freshness directive")
    if req.max_age is not None and current_age > req.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    stale_forbidden = resp.must_revalidate or (
        shared and (resp.proxy_revalidate or resp.s_maxage is not None)
    )
    grace = resp.stale_while_revalidate
    if not stale_forbidden and grace is not None and current_age < lifetime + grace:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")

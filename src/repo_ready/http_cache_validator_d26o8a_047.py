"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record. Directive names are matched case-insensitively
and both token and quoted-string arguments are accepted. Malformed
delta-seconds arguments (negative, non-integer, missing) never raise: the
directive value is dropped and the problem is listed in ``errors``.

``evaluate_cache`` combines request and response directives with timing
information and returns a :class:`CacheDecision` holding the freshness
lifetime (RFC 9111 section 4.2.1), the current age (section 4.2.3) and one
deterministic action, checked in this order:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: response ``no-cache``, or a malformed response freshness
  directive (the response is treated as stale);
- ``revalidate``: request ``no-cache`` or a request ``max-age`` below the
  current age, unless the response is ``immutable`` and still fresh;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale, but within its
  ``stale-while-revalidate`` window;
- ``revalidate``: otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2^31 are capped to it.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
_FRESHNESS_DIRECTIVES = frozenset({"max-age", "s-maxage"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = ()

    @property
    def has_malformed_freshness(self) -> bool:
        """True when a ``max-age`` or ``s-maxage`` argument was rejected."""
        return any(error.split(":", 1)[0] in _FRESHNESS_DIRECTIVES for error in self.errors)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate_cache`."""

    action: str
    freshness_lifetime: float
    current_age: float
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return the delta-seconds value of ``raw``, or ``None`` if malformed."""
    if raw is None:
        return None
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not raw.isascii() or not raw.isdigit():
        return None
    return min(int(raw), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored.

    When a directive repeats, its first occurrence wins.
    """
    values: dict[str, object] = {}
    errors: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        raw = argument.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            seconds = _parse_delta_seconds(raw)
            if seconds is None:
                errors.append(f"{name}: invalid delta-seconds {raw!r}")
            elif field not in values:
                values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms (no-cache="Set-Cookie") are treated as the
            # unqualified, more restrictive directive.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, errors=tuple(errors))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    Shared caches prefer ``s-maxage``; then ``max-age``; then ``Expires``
    minus ``Date``. Without explicit freshness information the lifetime is 0
    (no heuristic freshness is applied); a malformed ``max-age`` or
    ``s-maxage`` also yields 0 so the response is treated as stale.
    """
    if response.has_malformed_freshness:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int = 0,
) -> float:
    """Current age in seconds per RFC 9111 section 4.2.3.

    ``date`` is the ``Date`` header (defaults to ``response_time``) and
    ``age_value`` the ``Age`` header; all times are epoch seconds.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def evaluate_cache(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age_value: int = 0,
) -> CacheDecision:
    """Decide how a cache should treat a response; see the module docstring."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_value=age_value,
    )
    reasons = [f"request {error}" for error in request.errors]
    reasons += [f"response {error}" for error in response.errors]

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decide(BYPASS, "shared cache must not store a private response")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires revalidation")
    if response.has_malformed_freshness:
        return decide(REVALIDATE, "malformed freshness directive; treated as stale")

    fresh = lifetime > age
    request_wants_validation = request.no_cache or (
        request.max_age is not None and age > request.max_age
    )
    if request_wants_validation and not (response.immutable and fresh):
        return decide(REVALIDATE, "request directives require a validated response")
    if fresh:
        return decide(STORE_FRESH, f"fresh for another {lifetime - age:g}s")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return decide(SERVE_STALE, f"stale by {staleness:g}s within stale-while-revalidate={window}")
    return decide(REVALIDATE, f"stale by {staleness:g}s")

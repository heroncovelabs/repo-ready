"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` value. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and quoted values are
accepted. Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers (RFC 9111 section 1.2.2); malformed values are
dropped and their names recorded in ``CacheControl.invalid`` instead of raising.
Values above ``2**31`` are clamped to ``2**31``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide`` combines them into one of four deterministic actions, checked
in this order:

- ``bypass``: either side sends ``no-store``, or a shared cache sees ``private``;
- ``revalidate``: either side sends ``no-cache``, the request ``max-age`` is
  exceeded (unless the response is fresh and ``immutable``), or the response is
  stale and cannot be served stale;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale by no more than its
  ``stale-while-revalidate`` window and does not carry ``must-revalidate``.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "immutable", "private", "public", "must-revalidate"}
)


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
    must_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[tuple[str, str | None]]:
    directives: list[tuple[str, str | None]] = []
    for part in header.split(","):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if not sep:
            directives.append((name, None))
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        directives.append((name, value))
    return directives


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on bad input."""
    if not header:
        return CacheControl()
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for name, value in _split_directives(header):
        if name in seen:
            continue
        seen.add(name)
        attr = name.replace("-", "_")
        if name in AGE_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[attr] = seconds
        elif name in FLAG_DIRECTIVES:
            fields[attr] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``. A malformed governing
    directive, or no directive at all, yields a lifetime of zero (stale).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.invalid:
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
    age_value: object = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date_value`` defaults to ``response_time``; a missing or malformed ``Age``
    header counts as zero.
    """
    date = response_time if date_value is None else date_value
    age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0, response_time - date)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Return the cache action for a stored ``response`` of the given ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return result(REVALIDATE, "no-cache")

    fresh = age < lifetime
    if request.max_age is not None and age > request.max_age:
        if not (fresh and response.immutable):
            return result(REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(STORE_FRESH, "fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window and not response.must_revalidate:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")

"""RFC 9111 Cache-Control parsing and cache decision engine.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record (directive names are matched
case-insensitively).  :func:`decide` combines request and response directives
with the response age and freshness metadata and returns a :class:`CacheDecision`
whose ``action`` is one of :data:`ACTIONS`:

- ``"store_fresh"``: the response may be stored and served while fresh;
- ``"revalidate"``: a stored response must be validated before use;
- ``"serve_stale"``: a stale response may be served while it is revalidated in
  the background (``stale-while-revalidate``);
- ``"bypass"``: the response must not be stored or served from cache.

Malformed numeric arguments (negative or non-integer ``max-age`` and friends)
are ignored and recorded in ``CacheControl.errors`` instead of raising, so a
bad header never crashes the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "freshness_lifetime",
    "current_age",
    "decide",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error", "max-stale", "min-fresh")
_FLAGS = ("no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
          "proxy-revalidate", "must-understand", "private", "public", "immutable")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds values are ``int`` or ``None`` when absent or malformed.
    ``private`` and ``no-cache`` may carry field lists; only their presence is
    recorded here.  ``errors`` lists the malformed directives ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    errors: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds.  ``fresh`` is
    ``True`` while the response is within its freshness lifetime.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int
    fresh: bool
    stale_window: int = 0
    errors: tuple[str, ...] = field(default=())


def _parse_delta(name: str, value: str | None, errors: list[str]) -> int | None:
    """Return a non-negative integer delta-seconds value, or ``None`` (recording an error)."""
    if value is None:
        errors.append(f"{name}: missing value")
        return None
    text = value.strip().strip('"').strip()
    if not text.isascii() or not text.isdigit():
        errors.append(f"{name}: not a non-negative integer: {value!r}")
        return None
    return int(text)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` and empty strings yield an empty :class:`CacheControl`.  Directive
    names are case-insensitive; unknown directives are kept in ``unknown``.
    A delta-seconds directive with a missing, negative or non-integer value is
    ignored and reported in ``errors``.  The first occurrence of a directive wins.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, str | None] = {}
    errors: list[str] = []
    unknown: list[str] = []
    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            errors.append(f"empty directive: {item!r}")
            continue
        if name in values:
            continue
        values[name] = value.strip() if sep else None
    numbers: dict[str, int | None] = {}
    for name in _DELTA_SECONDS:
        if name in values:
            numbers[name] = _parse_delta(name, values[name], errors)
    flags = {name: (name in values) for name in _FLAGS}
    for name in values:
        if name not in _DELTA_SECONDS and name not in _FLAGS:
            unknown.append(name)
    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        max_stale=numbers.get("max-stale"),
        min_fresh=numbers.get("min-fresh"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        stale_if_error=numbers.get("stale-if-error"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        no_transform=flags["no-transform"],
        only_if_cached=flags["only-if-cached"],
        must_revalidate=flags["must-revalidate"],
        proxy_revalidate=flags["proxy-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        errors=tuple(errors),
        unknown=tuple(unknown),
    )


def _check_int(name: str, value: object, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def freshness_lifetime(response: CacheControl, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    For a shared cache ``s-maxage`` overrides ``max-age``.  Without either the
    lifetime is 0.  ``private`` responses are not fresh in a shared cache.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.private:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(age_header: int | None, date_value: int, response_time: int, request_time: int, now: int) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``age_header`` is the parsed Age header (``None`` when absent).  The times
    are integer seconds: ``date_value`` is the response Date, ``request_time``
    and ``response_time`` bracket the upstream exchange, ``now`` is the clock.
    Negative apparent ages are clamped to zero.
    """
    if age_header is not None:
        _check_int("age_header", age_header)
    for name, value in (("date_value", date_value), ("response_time", response_time),
                        ("request_time", request_time), ("now", now)):
        _check_int(name, value)
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    # RFC 9111 4.2.3: the delay is added to the Age header before taking the max.
    corrected_age_value = (age_header if age_header is not None else 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    has_validator: bool = False,
) -> CacheDecision:
    """Decide what a cache should do with a response.

    ``request`` and ``response`` are parsed Cache-Control records, ``age`` is the
    current age in seconds (see :func:`current_age`), ``shared`` selects shared
    cache rules, and ``has_validator`` says whether the stored response carries
    an ETag or Last-Modified validator.

    Precedence: ``no-store`` on either side yields ``bypass``.  A stored response
    within its lifetime is served as fresh.  A stale response with
    ``stale-while-revalidate`` covering its staleness is ``serve_stale``.
    Otherwise a stale or ``no-cache`` response must be revalidated.  A request
    ``no-cache`` always revalidates.  Stale responses that cannot be revalidated
    (no validator) are not usable; they fall back to ``revalidate`` as well.
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl records")
    _check_int("age", age)
    if not isinstance(shared, bool):
        raise TypeError("shared must be a bool")
    if response.no_store or request.no_store:
        return CacheDecision(BYPASS, "no-store", 0, age, False)
    lifetime = freshness_lifetime(response, shared)
    fresh = age < lifetime
    if request.no_cache:
        return CacheDecision(REVALIDATE, "request no-cache", lifetime, age, fresh)
    if response.no_cache:
        return CacheDecision(REVALIDATE, "response no-cache", lifetime, age, fresh)
    if fresh:
        return CacheDecision(STORE_FRESH, "fresh", lifetime, age, True)
    overrun = age - lifetime
    window = response.stale_while_revalidate or 0
    if window and overrun <= window:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate", lifetime, age, False, window)
    # A stale response is always revalidated; without a validator the
    # revalidation degenerates into a full fetch, which the caller handles.
    return CacheDecision(REVALIDATE, "stale", lifetime, age, False, window)

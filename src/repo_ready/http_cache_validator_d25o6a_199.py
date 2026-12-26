"""RFC 9111 Cache-Control directive parser and freshness/revalidation engine.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record.  :func:`decide` combines a
request directive set, a response directive set and the response timing
metadata into a :class:`CacheDecision` whose ``action`` is one of
:data:`ACTIONS`:

- ``"store_fresh"``: the response may be stored and served as fresh;
- ``"revalidate"``: the stored response must be revalidated before use;
- ``"serve_stale"``: the stale response may be served while it is revalidated
  in the background (``stale-while-revalidate``);
- ``"bypass"``: the response must not be stored or served from cache.

Malformed directives never raise.  A ``max-age``/``s-maxage`` value that is
not a non-negative integer is ignored (recorded in ``invalid``).  Directive
names and argument tokens are matched case-insensitively.

Shared caches use ``s-maxage`` in preference to ``max-age`` and refuse
``private`` responses; private caches ignore ``s-maxage``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "decide",
    "freshness_lifetime",
    "current_age",
    "parse_cache_control",
]

#: Possible cache actions, in documentation order.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_BOOLEAN_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
     "proxy-revalidate", "immutable", "public", "private", "must-understand"}
)
_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "max-stale", "min-fresh", "stale-while-revalidate", "stale-if-error"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Integer fields are ``None`` when absent or malformed.  ``invalid`` lists
    the names of directives whose argument was malformed, in input order.
    ``unknown`` lists unrecognised directive names, in input order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    invalid: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds.  ``stale`` is
    ``True`` when the response is past its freshness lifetime.
    """

    action: str
    freshness_lifetime: int
    current_age: int
    stale: bool
    reason: str


def _parse_delta(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is not a non-negative integer."""
    if value is None:
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def _split_directives(header: str) -> list[tuple[str, str | None]]:
    """Split a header into ``(name, argument)`` pairs, lower-casing names.

    Empty elements are skipped.  Quoted-string arguments are unquoted.
    """
    pairs: list[tuple[str, str | None]] = []
    for element in header.split(","):
        element = element.strip()
        if not element:
            continue
        name, sep, arg = element.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if sep:
            arg = arg.strip()
            if len(arg) >= 2 and arg[0] == arg[-1] == '"':
                arg = arg[1:-1]
            pairs.append((name, arg))
        else:
            pairs.append((name, None))
    return pairs


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` or an empty string yields an all-default :class:`CacheControl`.
    A non-string raises :class:`TypeError`.  Malformed delta-seconds arguments
    are recorded in ``invalid`` and leave the field ``None``.  A repeated
    delta directive keeps the first valid value.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")

    values: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    unknown: list[str] = []
    for name, arg in _split_directives(header):
        if name in _DELTA_DIRECTIVES:
            if arg is not None and name == "max-stale" and arg == "":
                # max-stale may appear without an argument in requests.
                flags.add(name)
                continue
            number = _parse_delta(arg)
            if number is None:
                if name != "max-stale" or arg is not None:
                    invalid.append(name)
                    continue
            if name not in values or values[name] is None:
                values[name] = number
        elif name in _BOOLEAN_DIRECTIVES:
            flags.add(name)
        else:
            unknown.append(name)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        invalid=tuple(invalid),
        unknown=tuple(unknown),
    )


def _as_control(value: str | CacheControl | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when absent or not a non-negative integer.

    Malformed values (negative, fractional, non-numeric) are ignored, as
    RFC 9111 section 5.1 requires, rather than raising.
    """
    return _parse_delta(value)


def freshness_lifetime(response: str | CacheControl | None, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.
    A private cache uses ``max-age`` and ignores ``s-maxage``.  Without an
    explicit lifetime the result is ``0`` (heuristic freshness is not modelled).
    """
    control = _as_control(response)
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    ``request_time``, ``response_time`` and ``now`` are clock values in
    seconds, ``date`` is the origin ``Date`` as a clock value (``None`` when
    absent) and ``age_value`` is the parsed ``Age`` header (``None`` when
    absent or malformed).  Times are checked for ordering: a response time
    before the request time, or ``now`` before the response time, raises
    :class:`ValueError`.
    """
    for label, moment in (("request_time", request_time), ("response_time", response_time), ("now", now)):
        if isinstance(moment, bool) or not isinstance(moment, (int, float)):
            raise TypeError(f"{label} must be a number, got {type(moment).__name__}")
    if response_time < request_time:
        raise ValueError("response_time must not be earlier than request_time")
    if now < response_time:
        raise ValueError("now must not be earlier than response_time")
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    corrected_age_value = (age_value or 0) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return int(corrected_initial_age + resident_time)


def decide(
    request: str | CacheControl | None,
    response: str | CacheControl | None,
    *,
    age: int,
    shared: bool = True,
) -> CacheDecision:
    """Decide how a cache should treat a stored or incoming response.

    ``age`` is the current age in whole seconds (see :func:`current_age`) and
    must be a non-negative integer; booleans and other types raise
    :class:`TypeError`, negative values :class:`ValueError`.

    Precedence: ``no-store`` on either side bypasses; a ``private`` response
    bypasses a shared cache; ``no-cache`` on the response or the request forces
    revalidation; otherwise freshness decides between ``store_fresh``,
    ``serve_stale`` (within ``stale-while-revalidate``) and ``revalidate``.
    """
    if isinstance(age, bool) or not isinstance(age, int):
        raise TypeError(f"age must be an integer, got {type(age).__name__}")
    if age < 0:
        raise ValueError("age must not be negative")
    req = _as_control(request)
    res = _as_control(response)
    lifetime = freshness_lifetime(res, shared=shared)

    def result(action: str, stale: bool, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, stale, reason)

    if req.no_store:
        return result(BYPASS, False, "request no-store")
    if res.no_store:
        return result(BYPASS, False, "response no-store")
    if shared and res.private:
        return result(BYPASS, False, "private response in shared cache")
    if res.no_cache:
        return result(REVALIDATE, age >= lifetime, "response no-cache")
    if req.no_cache:
        return result(REVALIDATE, age >= lifetime, "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, age >= lifetime, "request max-age exceeded")
    if age < lifetime:
        return result(STORE_FRESH, False, "fresh")
    overrun = age - lifetime
    if res.stale_while_revalidate is not None and overrun < res.stale_while_revalidate:
        return result(SERVE_STALE, True, "stale within stale-while-revalidate")
    return result(REVALIDATE, True, "stale")

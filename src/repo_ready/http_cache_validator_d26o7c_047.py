"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value into a frozen :class:`CacheControl`; directive names are matched
case-insensitively.  Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``stale-if-error``) must be unsigned decimal
integers; a malformed, negative or conflicting occurrence is not applied and
its name is recorded in ``CacheControl.invalid`` instead of raising.

:func:`parse_age` reads an ``Age`` header the same way and returns ``None`` for
malformed or negative values.

:func:`freshness_lifetime` picks the lifetime for a shared or private cache:
a shared cache prefers ``s-maxage`` over ``max-age``, a private cache ignores
``s-maxage``.  :func:`current_age` implements the RFC 9111 section 4.2.3
computation.  :func:`decide` returns one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or used (``no-store`` on either
  side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin before
  use (``no-cache``, a request ``max-age`` exceeded, or stale without an
  allowed stale window);
- ``serve_stale``: the response is stale but may be served while it is
  revalidated in the background (``stale-while-revalidate``);
- ``store_fresh``: the response is fresh and may be stored and served.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Possible cache actions, see the module docstring.
BYPASS = "bypass"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
STORE_FRESH = "store_fresh"
ACTIONS: tuple[str, ...] = (BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "proxy-revalidate", "immutable", "public", "private"}
)
_DELTA_RE = re.compile(r"[0-9]+")
_SPLIT_RE = re.compile(r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means the directive is absent."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: an action from :data:`ACTIONS` and a short reason."""

    action: str
    reason: str


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty gives no directives."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, object] = {}
    invalid: list[str] = []
    for part in _SPLIT_RE.split(header):
        token = part.strip()
        if not token:
            continue
        name, has_value, raw = token.partition("=")
        name = name.strip().lower()
        raw = raw.strip()
        if name in _DELTA_DIRECTIVES:
            if not has_value or not _DELTA_RE.fullmatch(raw):
                invalid.append(name)
                continue
            number = int(raw)
            if name in values and values[name] != number:
                invalid.append(name)
                values.pop(name)
                continue
            values[name] = number
        elif name in _FLAG_DIRECTIVES:
            # no-cache and private may carry a field-name argument; the directive
            # still applies to the whole response, so only its presence is kept.
            values[name] = True
    return CacheControl(
        max_age=values.get("max-age"),  # type: ignore[arg-type]
        s_maxage=values.get("s-maxage"),  # type: ignore[arg-type]
        stale_while_revalidate=values.get("stale-while-revalidate"),  # type: ignore[arg-type]
        stale_if_error=values.get("stale-if-error"),  # type: ignore[arg-type]
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        must_revalidate=bool(values.get("must-revalidate")),
        proxy_revalidate=bool(values.get("proxy-revalidate")),
        immutable=bool(values.get("immutable")),
        public=bool(values.get("public")),
        private=bool(values.get("private")),
        invalid=tuple(dict.fromkeys(invalid)),
    )


def parse_age(value: str | None) -> int | None:
    """Return the ``Age`` header as non-negative seconds, or ``None`` if absent or malformed."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age must be a string or None, got {type(value).__name__}")
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return int(text)


def freshness_lifetime(control: CacheControl, shared: bool) -> int | None:
    """Return the explicit freshness lifetime in seconds, or ``None`` when none is given.

    A shared cache uses ``s-maxage`` when present and otherwise ``max-age``; a
    private cache ignores ``s-maxage``.
    """
    if not isinstance(control, CacheControl):
        raise TypeError(f"control must be a CacheControl, got {type(control).__name__}")
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    if shared and control.s_maxage is not None:
        return control.s_maxage
    return control.max_age


def _check_time(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return float(value)


def current_age(
    *,
    age_header: int | None,
    date: float | None,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Compute the current age of a stored response (RFC 9111 section 4.2.3).

    ``age_header`` is the parsed ``Age`` value (see :func:`parse_age`) or ``None``;
    ``date`` is the origin ``Date`` as seconds, or ``None`` when unknown.  Times
    are in seconds on one clock and must satisfy
    ``request_time <= response_time <= now``.
    """
    request_time = _check_time("request_time", request_time)
    response_time = _check_time("response_time", response_time)
    now = _check_time("now", now)
    if age_header is not None:
        if isinstance(age_header, bool) or not isinstance(age_header, int) or age_header < 0:
            raise ValueError("age_header must be a non-negative integer or None")
    if date is not None:
        date = _check_time("date", date)
    if not request_time <= response_time <= now:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = (age_header or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Decide what a cache does with a stored response of current ``age`` seconds.

    ``response`` holds the stored response's directives and ``request`` the
    incoming request's.  Precedence: ``no-store`` on either side, then
    ``private`` in a shared cache, give ``bypass``; then ``no-cache`` on either
    side gives ``revalidate``.  The effective lifetime is the freshness lifetime
    capped by the request ``max-age``.  A response younger than that is
    ``store_fresh``.  An older one is ``serve_stale`` only within its
    ``stale-while-revalidate`` window and when neither ``must-revalidate`` nor
    (shared cache) ``proxy-revalidate`` applies; otherwise ``revalidate``.
    """
    for name, value in (("response", response), ("request", request)):
        if not isinstance(value, CacheControl):
            raise TypeError(f"{name} must be a CacheControl, got {type(value).__name__}")
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        raise TypeError(f"age must be a number, got {type(age).__name__}")
    if age != age or age < 0 or age == float("inf"):
        raise ValueError("age must be a finite non-negative number")
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")

    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")

    lifetime = freshness_lifetime(response, shared)
    if request.max_age is not None:
        lifetime = request.max_age if lifetime is None else min(lifetime, request.max_age)
    if lifetime is None:
        lifetime = 0
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")

    window = response.stale_while_revalidate
    must_not_serve = response.must_revalidate or (shared and response.proxy_revalidate)
    if window is not None and not must_not_serve and age - lifetime < window:
        return CacheDecision(SERVE_STALE, "within stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")

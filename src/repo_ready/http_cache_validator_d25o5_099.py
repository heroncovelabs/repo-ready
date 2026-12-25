"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value into a :class:`CacheControl` record; directive names are matched
case-insensitively.  :func:`freshnessLifetime` and :func:`currentAge` compute
the RFC 9111 section 4.2 values in whole seconds, and :func:`decide` maps a
request/response pair plus those values onto one of the :data:`ACTIONS`:

- ``store_fresh``: the response is fresh; store it and serve it;
- ``serve_stale``: the response is stale but may be served while it is
  revalidated in the background (``stale-while-revalidate``);
- ``revalidate``: the cache must revalidate with the origin before use;
- ``bypass``: the response must not be stored or served from the cache.

Malformed directives never raise.  A ``max-age``, ``s-maxage`` or
``stale-while-revalidate`` value that is not a plain run of ASCII digits (so
negative or non-integer values), or that is repeated with conflicting values,
is ignored and its name is recorded in :attr:`CacheControl.malformed`.
Invalid programmer inputs (wrong types, negative times) raise
:class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "currentAge",
    "current_age",
    "decide",
    "freshnessLifetime",
    "freshness_lifetime",
    "parseAgeHeader",
    "parseCacheControl",
    "parse_age_header",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
#: Cache actions, in documentation order.
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_FIELDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
}
_FLAG_FIELDS = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "no-transform": "no_transform",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "public": "public",
    "private": "private",
}
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_DELTA_RE = re.compile(r"[0-9]+")
# One directive: a run of characters that are neither a comma nor a quote,
# or a quoted string (which may contain commas).
_ELEMENT_RE = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,"])+')


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-second fields are ``None`` when absent or malformed.  ``private``
    and ``no_cache`` are booleans; ``private_fields`` and ``no_cache_fields``
    hold the lower-cased field names given as their arguments.  ``malformed``
    lists the names of directives that were ignored, in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    public: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`: an action from :data:`ACTIONS` and a reason."""

    action: str
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _field_names(value: str) -> tuple[str, ...]:
    return tuple(name.strip().lower() for name in _unquote(value).split(",") if name.strip())


def parseCacheControl(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty gives defaults.

    Raises :class:`TypeError` when ``header`` is neither a string nor ``None``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, object] = {}
    malformed: list[str] = []
    conflicted: set[str] = set()
    for match in _ELEMENT_RE.finditer(header):
        element = match.group(0).strip()
        if not element:
            continue
        name, has_value, raw = element.partition("=")
        name = name.strip().lower()
        raw = raw.strip()
        if not _TOKEN_RE.fullmatch(name):
            malformed.append(element)
            continue
        if name in _DELTA_FIELDS:
            field = _DELTA_FIELDS[name]
            if not has_value or not _DELTA_RE.fullmatch(raw):
                malformed.append(name)
                continue
            number = int(raw)
            if field in values and values[field] != number:
                conflicted.add(field)
            values.setdefault(field, number)
        elif name in ("no-cache", "private") and has_value:
            values[_FLAG_FIELDS[name]] = True
            values[_FLAG_FIELDS[name] + "_fields"] = _field_names(raw)
        elif name in _FLAG_FIELDS:
            values[_FLAG_FIELDS[name]] = True
        else:
            # Unknown extension directives are ignored, not malformed.
            continue
    for field in conflicted:
        values.pop(field, None)
        malformed.append(next(k for k, v in _DELTA_FIELDS.items() if v == field))
    values["malformed"] = tuple(malformed)
    return CacheControl(**values)  # type: ignore[arg-type]


parse_cache_control = parseCacheControl


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def parseAgeHeader(value: str | None) -> int | None:
    """Return the ``Age`` header as whole seconds, or ``None`` when absent or malformed.

    Only a plain run of ASCII digits is accepted, so negative and non-integer
    values are treated as absent rather than raising.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age header must be a string or None, got {type(value).__name__}")
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return int(text)


def freshnessLifetime(response: CacheControl, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  Without either directive the lifetime is 0.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def currentAge(
    age_header: str | int | None,
    date_epoch: int | None,
    response_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3, simplified).

    ``age_header`` is the raw ``Age`` value (a string, an int, or ``None``; a
    malformed string counts as absent).  ``date_epoch`` is the ``Date`` header
    as epoch seconds, or ``None``.  ``response_time`` and ``now`` are epoch
    seconds and ``now`` must not precede ``response_time``.
    """
    _check_seconds("response_time", response_time)
    _check_seconds("now", now)
    if now < response_time:
        raise ValueError("now must not be earlier than response_time")
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        age = _check_seconds("age_header", age_header)
    else:
        age = parseAgeHeader(age_header) or 0
    apparent_age = 0
    if date_epoch is not None:
        apparent_age = max(0, response_time - _check_seconds("date_epoch", date_epoch))
    corrected_initial_age = max(apparent_age, age)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    lifetime: int,
    age: int,
    shared: bool = False,
) -> CacheDecision:
    """Choose a cache action for a stored response.

    ``lifetime`` and ``age`` are seconds, normally from :func:`freshnessLifetime`
    and :func:`currentAge`.  ``shared`` selects a shared cache.  Precedence:
    ``no-store`` (either side) bypasses; a ``private`` response bypasses a
    shared cache; ``no-cache`` (either side) revalidates; a request ``max-age``
    caps the lifetime; a fresh response is stored; a stale response may be
    served while revalidating within ``stale-while-revalidate`` unless it must
    be revalidated; otherwise the cache revalidates.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheControl):
        raise TypeError(f"request must be a CacheControl or None, got {type(request).__name__}")
    _check_seconds("lifetime", lifetime)
    _check_seconds("age", age)
    if response.no_store or (request is not None and request.no_store):
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if response.no_cache or (request is not None and request.no_cache):
        return CacheDecision(REVALIDATE, "no-cache")
    effective = lifetime
    if request is not None and request.max_age is not None:
        effective = min(effective, request.max_age)
    if age < effective:
        return CacheDecision(STORE_FRESH, "fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    if must_revalidate:
        return CacheDecision(REVALIDATE, "stale, must-revalidate")
    overshoot = age - effective
    if response.stale_while_revalidate is not None and overshoot < response.stale_while_revalidate:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")


current_age = currentAge
freshness_lifetime = freshnessLifetime
parse_age_header = parseAgeHeader

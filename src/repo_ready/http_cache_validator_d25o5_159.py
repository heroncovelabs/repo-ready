"""RFC 9111 Cache-Control directive parser and freshness/revalidation engine.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record.  :func:`decide` combines a
request directive set, a response directive set and the response timing
facts into a :class:`CacheDecision` whose ``action`` is one of
:data:`ACTIONS`:

- ``"store_fresh"``: the response may be stored and served as fresh;
- ``"revalidate"``: a stored response must be validated with the origin;
- ``"serve_stale"``: the stale response may be served while it is revalidated
  in the background (``stale-while-revalidate``);
- ``"bypass"``: the response must not be stored or used from cache.

Parsing rules
-------------
Directive names are case-insensitive.  Delta-seconds values must be a non-empty
run of ASCII digits (no sign, no fraction, no whitespace inside); anything else
makes that directive invalid and it is ignored, and the reason is recorded in
``CacheControl.errors``.  Quoted-string values are unquoted before checking.
A repeated delta-seconds directive is invalid when its values disagree.
Unknown directives are kept in ``CacheControl.extensions``.

Freshness
---------
``freshness_lifetime`` is ``s-maxage`` for a shared cache when present, else
``max-age``, else ``0``.  The caller supplies ``current_age`` in seconds (for
example from :func:`parse_age` on the ``Age`` header); it is never derived
from clock values here, which keeps decisions deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Possible cache actions, in documentation order.
ACTIONS: tuple[str, ...] = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")

#: Directives whose value is a delta-seconds integer.
_DELTA_DIRECTIVES: tuple[str, ...] = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
#: Directives that take no value.
_FLAG_DIRECTIVES: tuple[str, ...] = ("no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
                                     "proxy-revalidate", "must-understand", "private", "public", "immutable")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; names are lower case.

    ``max_age``, ``s_maxage``, ``stale_while_revalidate`` and ``stale_if_error``
    hold valid delta-seconds values or ``None``.  ``flags`` holds the
    value-less directives present.  ``extensions`` maps unknown directive
    names to their unquoted value (``""`` when none).  ``errors`` lists the
    invalid directives as ``"name: reason"`` strings, in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    flags: frozenset[str] = frozenset()
    extensions: dict[str, str] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def has(self, flag: str) -> bool:
        """Return ``True`` when the value-less directive ``flag`` is present."""
        return flag in self.flags


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``action`` is one of :data:`ACTIONS`; ``freshness_lifetime`` and
    ``current_age`` are whole seconds; ``reason`` is a short fixed phrase.
    """

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


def _is_delta(value: str) -> bool:
    return bool(_DELTA_RE.fullmatch(value))


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value (request or response side).

    ``None`` and empty or blank strings yield an empty :class:`CacheControl`.
    Non-string input raises :class:`TypeError`.  Malformed directives never
    raise; they are recorded in ``errors`` and otherwise ignored.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")

    values: dict[str, int] = {}
    flags: set[str] = set()
    extensions: dict[str, str] = {}
    errors: list[str] = []

    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip() if sep else ""
        if not _TOKEN_RE.fullmatch(name):
            errors.append(f"{name or '(empty)'}: invalid directive name")
            continue
        if name in _DELTA_DIRECTIVES:
            unquoted = _unquote(value)
            if not sep or not _is_delta(unquoted):
                errors.append(f"{name}: value must be a non-negative integer")
                continue
            number = int(unquoted)
            if name in values and values[name] != number:
                errors.append(f"{name}: conflicting values")
                values.pop(name)
                continue
            values[name] = number
        elif name in _FLAG_DIRECTIVES:
            # no-cache and private may name fields in a quoted list (RFC 9111
            # section 5.2.2); the directive is still present, so keep the flag.
            if sep and name not in ("no-cache", "private"):
                errors.append(f"{name}: directive takes no value")
                continue
            flags.add(name)
        else:
            extensions[name] = _unquote(value)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        flags=frozenset(flags),
        extensions=extensions,
        errors=tuple(errors),
    )


def parse_age(value: str | None) -> int:
    """Return the ``Age`` header as whole seconds; malformed values give ``0``.

    ``None`` gives ``0``.  A valid value is a non-empty run of ASCII digits.
    Negative, fractional, signed or otherwise malformed values are rejected
    safely by returning ``0``; they never raise.
    """
    if value is None:
        return 0
    if not isinstance(value, str):
        raise TypeError(f"age must be a string or None, got {type(value).__name__}")
    stripped = value.strip()
    if not _is_delta(stripped):
        return 0
    return int(stripped)


def freshness_lifetime(directives: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` when present, which overrides ``max-age``.
    A private cache ignores ``s-maxage``.  Without either, the lifetime is ``0``.
    """
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    return 0


def compute_current_age(
    *,
    now: int,
    request_time: int,
    response_time: int,
    date_value: int,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    All timestamps are whole seconds on one clock.  ``age_value`` is the parsed
    ``Age`` header (see :func:`parse_age`); ``date_value`` is the ``Date``
    header as seconds.  Formula::

        apparent_age          = max(0, response_time - date_value)
        response_delay        = response_time - request_time
        corrected_age_value   = age_value + response_delay
        corrected_initial_age = max(apparent_age, corrected_age_value)
        resident_time         = now - response_time
        current_age           = corrected_initial_age + resident_time

    Each timestamp and ``age_value`` must be an ``int`` (booleans rejected),
    ``age_value`` and ``date_value`` must be ``>= 0``, and ``request_time``
    must not exceed ``response_time`` nor ``response_time`` exceed ``now``;
    otherwise :class:`ValueError` is raised.
    """
    for label, value in (
        ("now", now),
        ("request_time", request_time),
        ("response_time", response_time),
        ("date_value", date_value),
        ("age_value", age_value),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if age_value < 0 or date_value < 0:
        raise ValueError("age_value and date_value must be >= 0")
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    *,
    current_age: int,
    request: CacheControl | None = None,
    shared: bool = True,
    stale_by: int | None = None,
) -> CacheDecision:
    """Decide how a cache handles a response.

    ``current_age`` is the response age in seconds and must be an ``int`` that
    is ``>= 0``; negative or boolean values raise :class:`ValueError` or
    :class:`TypeError`.  ``stale_by`` is the number of seconds the response has
    been stale; ``None`` means ``max(0, current_age - lifetime)``.  Precedence:

    1. ``no-store`` on the request or response: ``bypass``.
    2. ``private`` in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or response, or freshness lifetime ``0``
       with no staleness allowance: ``revalidate`` (``store_fresh`` is never
       chosen while stale).
    4. Fresh (``current_age < lifetime``): ``store_fresh``.
    5. Stale within ``stale-while-revalidate``: ``serve_stale``.
    6. Otherwise: ``revalidate``.
    """
    if not isinstance(current_age, int) or isinstance(current_age, bool):
        raise TypeError(f"current_age must be an int, got {type(current_age).__name__}")
    if current_age < 0:
        raise ValueError("current_age must be >= 0")
    if stale_by is not None and (not isinstance(stale_by, int) or isinstance(stale_by, bool) or stale_by < 0):
        raise ValueError("stale_by must be None or an int >= 0")
    req = request if request is not None else CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    if req.has("no-store") or response.has("no-store"):
        return CacheDecision("bypass", lifetime, current_age, "no-store")
    if shared and response.has("private"):
        return CacheDecision("bypass", lifetime, current_age, "private response in shared cache")
    if req.has("no-cache") or response.has("no-cache"):
        return CacheDecision("revalidate", lifetime, current_age, "no-cache")

    is_stale = current_age >= lifetime
    if not is_stale:
        return CacheDecision("store_fresh", lifetime, current_age, "fresh")

    over = stale_by if stale_by is not None else current_age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and over <= swr:
        return CacheDecision("serve_stale", lifetime, current_age, "stale-while-revalidate")
    return CacheDecision("revalidate", lifetime, current_age, "stale")

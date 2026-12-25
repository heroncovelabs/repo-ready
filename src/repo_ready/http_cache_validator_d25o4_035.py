"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

Pure standard library and deterministic: every timestamp is supplied by the
caller as whole seconds, and no clock is read.

:func:`parse_cache_control` reads a request or response header.  Directive
names are case-insensitive, arguments may be tokens or quoted strings and
unknown directives are ignored.  An argument of ``max-age``, ``s-maxage`` or
``stale-while-revalidate`` that is missing, negative or not an integer, or that
conflicts with a repeat of the same directive, never raises: the value is left
as ``None`` and the directive is named in :attr:`CacheControl.invalid`.  Values
above :data:`MAX_DELTA_SECONDS` are capped to it.

:func:`freshness_lifetime` takes ``s-maxage`` (shared caches only), then
``max-age``, then ``Expires - Date``, else 0 (no heuristic freshness).  A
malformed ``max-age`` or ``s-maxage`` that applies makes the response stale.

:func:`decide` picks one :class:`CacheAction`, the first rule that matches:

1. ``no-store`` on the request or response: ``bypass``.
2. ``private`` response in a shared cache: ``bypass``.
3. ``no-cache`` on the request or response: ``revalidate``.
4. Age above the request ``max-age``: ``revalidate`` (skipped for a fresh
   ``immutable`` response, which a reload need not revalidate).
5. Age below the freshness lifetime: ``store_fresh``.
6. Stale, within ``stale-while-revalidate`` seconds and stale reuse not
   forbidden: ``serve_stale``.  It is forbidden by a request ``max-age``, by
   ``must-revalidate`` and, in shared caches, by ``proxy-revalidate`` or
   ``s-maxage``.
7. Otherwise: ``revalidate``.

Field-qualified ``no-cache="..."`` and ``private="..."`` are treated like the
unqualified directives, the conservative reading.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Largest delta-seconds value kept (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2147483648

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
# A list member: commas inside a closed quoted string do not split it, while an
# unterminated quote is an ordinary character so later directives are not lost.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS = re.compile(r"[0-9]+")


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` holds the sorted names of delta-seconds directives whose
    argument was rejected.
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
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action with the figures and reason behind it."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` when malformed."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # The length check avoids converting arbitrarily long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` value, or several field lines of it.

    ``None`` and empty strings give no directives.

    Raises:
        TypeError: if ``header`` is not ``None``, a string or strings.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("header lines must be strings")

    flags: set[str] = set()
    deltas: dict[str, set[int | None]] = {}
    for line in lines:
        for member in _MEMBER.findall(line):
            name, _, argument = member.partition("=")
            name = name.strip().lower()
            if name not in _DELTA_DIRECTIVES:
                flags.add(name)
                continue
            argument = argument.strip()
            if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                argument = argument[1:-1]
            deltas.setdefault(name, set()).add(_delta_seconds(argument))

    values: dict[str, int] = {}
    invalid: list[str] = []
    for name, seen in deltas.items():
        value = next(iter(seen))
        if len(seen) == 1 and value is not None:
            values[name] = value
        else:
            invalid.append(name)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(sorted(invalid)),
    )


def _check_seconds(name: str, value: object) -> None:
    """Raise ``TypeError`` unless ``value`` is an integer (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer number of seconds")


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the freshness lifetime of a response in seconds.

    ``expires`` and ``date`` are the header times in epoch seconds; ``Expires``
    is used only when both are given and no max-age directive applies.

    Raises:
        TypeError: if ``date`` or ``expires`` is neither ``None`` nor an int.
    """
    for name, value in (("date", date), ("expires", expires)):
        if value is not None:
            _check_seconds(name, value)
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is None or expires is None:
        return 0
    return max(0, expires - date)


def current_age(
    *,
    age: int | str | None = None,
    date: int | None = None,
    request_time: int | None = None,
    response_time: int = 0,
    now: int | None = None,
) -> int:
    """Return the current age of a response (RFC 9111 section 4.2.3).

    ``age`` is the ``Age`` header; only its first list member counts, and a
    negative or non-integer one is ignored.  ``date`` and ``request_time``
    default to ``response_time``, as does ``now``.  Clock skew never yields a
    negative interval.

    Raises:
        TypeError: if a time is not an int, or ``age`` is not an int, string
            or ``None``.
    """
    _check_seconds("response_time", response_time)
    date = response_time if date is None else date
    request_time = response_time if request_time is None else request_time
    now = response_time if now is None else now
    for name, value in (("date", date), ("request_time", request_time), ("now", now)):
        _check_seconds(name, value)
    if age is not None and (isinstance(age, bool) or not isinstance(age, (int, str))):
        raise TypeError("age must be an integer, a string or None")

    if isinstance(age, str):
        age_value = _delta_seconds(age.split(",")[0].strip()) or 0
    else:
        age_value = min(max(age or 0, 0), MAX_DELTA_SECONDS)

    apparent_age = max(0, response_time - date)
    corrected_age = age_value + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def decide(
    response_cache_control: str | Iterable[str] | None,
    *,
    request_cache_control: str | Iterable[str] | None = None,
    shared: bool = False,
    age: int | str | None = None,
    date: int | None = None,
    expires: int | None = None,
    request_time: int | None = None,
    response_time: int = 0,
    now: int | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a response.

    Arguments are as for :func:`parse_cache_control`,
    :func:`freshness_lifetime` and :func:`current_age`; a missing ``date`` is
    taken to be ``response_time``.

    Raises:
        TypeError: on arguments of the wrong type.
    """
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    current = current_age(
        age=age,
        date=date,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        date=response_time if date is None else date,
        expires=expires,
    )

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in a shared cache")
    if request.no_cache or response.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")

    fresh = current < lifetime
    if (
        request.max_age is not None
        and current > request.max_age
        and not (fresh and response.immutable)
    ):
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    stale_forbidden = (
        request.max_age is not None
        or response.must_revalidate
        or (
            shared
            and (
                response.proxy_revalidate
                or response.s_maxage is not None
                or "s-maxage" in response.invalid
            )
        )
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and current - lifetime < window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")

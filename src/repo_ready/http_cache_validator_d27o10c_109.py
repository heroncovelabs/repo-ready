"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Three entry points:

- :func:`parse_cache_control` turns request or response ``Cache-Control``
  header values into a :class:`CacheControl`.  Directive names are matched
  case-insensitively.  Malformed delta-seconds values (missing, negative, or
  containing anything other than the digits ``0``-``9``, optionally quoted)
  never raise: the directive is recorded in ``CacheControl.malformed`` and
  its value is left as ``None``.
- :func:`freshness_lifetime` returns the freshness lifetime in seconds.  A
  shared cache honours ``s-maxage`` and a private cache ignores it.  A
  malformed governing directive yields a lifetime of 0 (stale) and does not
  fall back to ``max-age``.
- :func:`current_age` computes the current age following RFC 9111 4.2.3, and
  :func:`decide` maps request/response directives plus the current age to one
  of the actions ``store_fresh``, ``revalidate``, ``serve_stale`` or
  ``bypass``.

Delta-seconds values above 2**31 are valid and are clamped to 2**31.
A malformed ``Age`` header is treated as maximally old (2**31) so that the
response is never considered fresher than it is.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

MAX_DELTA_SECONDS = 2**31

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")

_MAX_AGE = "max-age"
_S_MAXAGE = "s-maxage"
_SWR = "stale-while-revalidate"


class CacheAction(str, Enum):
    """Deterministic cache decision returned by :func:`decide`."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent or malformed; use ``malformed`` to tell the two apart.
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
    private_fields: frozenset[str] = frozenset()
    malformed: frozenset[str] = frozenset()
    unknown: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Decision:
    """Result of :func:`decide`."""

    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: float


def _parse_delta(raw: str | None) -> int | None:
    """Return the delta-seconds value, clamped to 2**31, or ``None`` if malformed."""
    if raw is None:
        return None
    text = raw
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(value: str) -> list[str]:
    """Split a Cache-Control list on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(" \t") for p in parts if p.strip(" \t")]


def _field_names(raw: str | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    return frozenset(
        name.strip().lower() for name in text.split(",") if name.strip()
    )


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    Never raises for malformed input.  Repeated delta-seconds directives with
    conflicting values are marked malformed.  Unknown directives are kept in
    ``unknown`` and otherwise ignored.
    """
    if value is None:
        return CacheControl()
    if isinstance(value, str):
        values: list[str] = [value]
    else:
        values = [v for v in value if isinstance(v, str)]

    seen_values: dict[str, int | None] = {}
    malformed: set[str] = set()
    unknown: set[str] = set()
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "immutable": False,
        "private": False,
        "public": False,
    }
    private_fields: frozenset[str] = frozenset()

    for header in values:
        for item in _split_directives(header):
            name, sep, raw = item.partition("=")
            name = name.strip().lower()
            raw_value = raw.strip(" \t") if sep else None
            if not _TOKEN_RE.fullmatch(name):
                unknown.add(name)
                continue
            if name in (_MAX_AGE, _S_MAXAGE, _SWR):
                parsed = _parse_delta(raw_value)
                if parsed is None:
                    malformed.add(name)
                    seen_values.setdefault(name, None)
                    continue
                if name in seen_values and seen_values[name] != parsed:
                    malformed.add(name)
                    seen_values[name] = None
                    continue
                if name in malformed:
                    continue
                seen_values[name] = parsed
            elif name in flags:
                flags[name] = True
                if name == "private":
                    private_fields = private_fields | _field_names(raw_value)
            else:
                unknown.add(name)

    def got(name: str) -> int | None:
        return None if name in malformed else seen_values.get(name)

    return CacheControl(
        max_age=got(_MAX_AGE),
        s_maxage=got(_S_MAXAGE),
        stale_while_revalidate=got(_SWR),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        private_fields=private_fields,
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime of ``response`` in whole seconds.

    A shared cache uses ``s-maxage`` when it is present; a malformed
    ``s-maxage`` yields 0 and does not fall back to ``max-age``.  A private
    cache ignores ``s-maxage`` entirely.  Malformed or absent ``max-age``
    yields 0 when no ``s-maxage`` applies.
    """
    if shared:
        if _S_MAXAGE in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if _MAX_AGE in response.malformed:
        return 0
    return response.max_age or 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 4.2.3).

    ``age_header`` is the raw ``Age`` field value; a malformed value counts
    as 2**31 seconds.  A missing ``date`` is taken to equal ``response_time``.
    """
    response_delay = max(0.0, response_time - request_time)
    apparent_age = 0.0
    if date is not None:
        apparent_age = max(0.0, response_time - date)
    if age_header is None:
        age_value = 0
    else:
        parsed = _parse_delta(age_header.strip(" \t"))
        age_value = MAX_DELTA_SECONDS if parsed is None else parsed
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
) -> Decision:
    """Choose the cache action for a stored response of ``age`` seconds.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response: ``bypass``.
    2. Shared cache and a ``private`` response: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. Request ``max-age`` below the current age: ``revalidate``.
    5. Age below the freshness lifetime: ``store_fresh``.
    6. Stale, but within ``stale-while-revalidate`` and not
       ``must-revalidate``: ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0.0, float(age))

    def result(action: CacheAction, reason: str) -> Decision:
        return Decision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return result(CacheAction.STORE_FRESH, "fresh")
    window = response.stale_while_revalidate or 0
    if not response.must_revalidate and window > 0 and age - lifetime < window:
        return result(CacheAction.SERVE_STALE, "stale-while-revalidate window")
    return result(CacheAction.REVALIDATE, "stale")


__all__ = [
    "CacheAction",
    "CacheControl",
    "Decision",
    "MAX_DELTA_SECONDS",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

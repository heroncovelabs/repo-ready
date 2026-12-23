"""RFC 9111 ``Cache-Control`` parsing and cache decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a frozen :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted-string arguments are unwrapped, and unknown
directives are ignored.  Delta-seconds arguments that are not plain
non-negative integers (for example ``-1``, ``1.5`` or ``abc``) are dropped
and their names are recorded in ``CacheControl.malformed`` instead of raising.

``decide_action`` maps a request/response pair plus the current age onto one
of four deterministic actions:

* ``bypass`` - neither serve nor store (``no-store`` on either side, or a
  ``private`` response in a shared cache);
* ``store_fresh`` - the stored response is fresh and may be served;
* ``serve_stale`` - the response is stale but inside its
  ``stale-while-revalidate`` window;
* ``revalidate`` - the response must be validated with the origin first.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_action",
    "parse_age",
    "parse_cache_control",
]

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate")
_ASCII_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent integers are ``None``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: Tuple[str, ...] = field(default_factory=tuple)


def _split_directives(header: str) -> list:
    """Split on commas that are not inside a quoted-string."""
    parts = []
    buf = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            buf.append(ch)
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def parse_age(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value; return ``None`` if it is not a plain non-negative integer."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if not text or not set(text) <= _ASCII_DIGITS:
        return None
    return int(text)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    ``None`` or an empty string yields a default :class:`CacheControl`.
    Malformed delta-seconds directives never raise; they are reported in
    ``malformed``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    values = {}
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "immutable": False,
        "private": False,
        "public": False,
    }
    malformed = []

    for part in _split_directives(header):
        name, sep, arg = part.partition("=")
        name = name.strip().lower()
        arg = arg.strip() if sep else None
        if name in _DELTA_SECONDS:
            number = parse_age(arg)
            # A malformed or conflicting duplicate clears the directive, so a
            # bad value can never silently drive the decision.
            if number is None or (name in values and values[name] != number):
                if name not in malformed:
                    malformed.append(name)
                values[name] = None
                continue
            values[name] = number
        elif name in flags:
            flags[name] = True

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        malformed=tuple(malformed),
    )


def compute_freshness_lifetime(response: CacheControl, shared: bool) -> Optional[int]:
    """Return the freshness lifetime in seconds, or ``None`` if none is declared.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age


def compute_current_age(
    age_header: Optional[int],
    date_epoch: Optional[float],
    response_time: float,
    now: float,
) -> float:
    """Compute the current age per RFC 9111 section 4.2.3.

    ``age_header`` is the parsed ``Age`` header (use :func:`parse_age`),
    ``date_epoch`` the parsed ``Date`` header as epoch seconds.  Negative
    intervals caused by clock skew are clamped to zero.
    """
    apparent_age = 0.0
    if date_epoch is not None:
        apparent_age = max(0.0, response_time - date_epoch)
    corrected_age_value = max(0, age_header) if age_header is not None else 0
    corrected_initial_age = max(apparent_age, float(corrected_age_value))
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: float,
    freshness_lifetime: Optional[int],
) -> str:
    """Return one of the ``ACTION_*`` constants for a cached exchange.

    Precedence: ``no-store`` (request or response) and, for shared caches,
    ``private`` responses force ``bypass``.  Then ``no-cache`` on either side
    or a missing freshness lifetime forces ``revalidate``.  The request
    ``max-age`` further limits the lifetime.  Stale responses are served only
    within the ``stale-while-revalidate`` window of the response.
    """
    if request.no_store or response.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS
    if request.no_cache or response.no_cache:
        return ACTION_REVALIDATE
    if freshness_lifetime is None:
        return ACTION_REVALIDATE

    lifetime = float(freshness_lifetime)
    if request.max_age is not None:
        lifetime = min(lifetime, float(request.max_age))

    if current_age < lifetime:
        return ACTION_STORE_FRESH

    swr = response.stale_while_revalidate
    if (
        swr is not None
        and not response.must_revalidate
        and current_age - lifetime <= swr
    ):
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE

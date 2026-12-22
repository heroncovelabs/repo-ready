"""Parse HTTP ``Cache-Control`` header values into typed directives.

The parser understands the five directives this project cares about:

* ``max-age=<seconds>`` -- freshness lifetime for shared and private caches.
* ``s-maxage=<seconds>`` -- freshness lifetime for shared caches only.
* ``no-store`` -- the response must not be stored at all.
* ``private`` -- only private (browser) caches may store the response.
* ``public`` -- any cache may store the response.

Parsing is strict and deterministic: a malformed value raises
:class:`CacheControlError` instead of being silently ignored, so callers can
treat a bad header as a hard failure.  Directive names are matched
case-insensitively (RFC 9111 section 5.2) and the result is independent of the
order in which directives appear in the header.

Example::

    >>> parse_cache_control("public, max-age=60, s-maxage=30")
    CacheControl(max_age=60, s_maxage=30, no_store=False, private=False, public=True)
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CacheControl",
    "CacheControlError",
    "KNOWN_DIRECTIVES",
    "parse_cache_control",
    "parse_cache_control_list",
]

#: Directives understood by this module, in canonical (lowercase) form.
KNOWN_DIRECTIVES: tuple[str, ...] = (
    "max-age",
    "s-maxage",
    "no-store",
    "private",
    "public",
)

#: Directives that take a ``<seconds>`` argument.
_DELTA_SECONDS_DIRECTIVES: frozenset[str] = frozenset({"max-age", "s-maxage"})

#: Directives that must not carry an argument.
_FLAG_DIRECTIVES: frozenset[str] = frozenset({"no-store", "private", "public"})

#: Upper bound for a delta-seconds value (RFC 9111 section 1.2.2).
_MAX_DELTA_SECONDS = 2**31 - 1


class CacheControlError(ValueError):
    """Raised when a ``Cache-Control`` header value is malformed."""


@dataclass(frozen=True)
class CacheControl:
    """Typed view of the supported ``Cache-Control`` directives.

    ``max_age`` and ``s_maxage`` are ``None`` when the directive is absent.
    The three flags default to ``False``.  Instances are immutable and compare
    by value, which keeps test assertions deterministic.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    no_store: bool = False
    private: bool = False
    public: bool = False

    def as_dict(self) -> dict[str, int | bool | None]:
        """Return the directives as a plain, JSON-friendly mapping."""
        return {
            "max-age": self.max_age,
            "s-maxage": self.s_maxage,
            "no-store": self.no_store,
            "private": self.private,
            "public": self.public,
        }


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a single ``Cache-Control`` header value.

    ``None`` and the empty/whitespace-only string mean "no directives" and
    yield an all-default :class:`CacheControl`.  Any other malformed input
    raises :class:`CacheControlError`; the message names the offending
    directive so failures are easy to diagnose.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise CacheControlError(
            f"header must be a string or None, got {type(header).__name__}"
        )
    if not header.strip():
        return CacheControl()

    values: dict[str, int | bool] = {}
    for raw_directive in header.split(","):
        name, argument = _split_directive(raw_directive)
        if name in _DELTA_SECONDS_DIRECTIVES:
            value: int | bool = _parse_delta_seconds(name, argument)
        else:
            _reject_argument(name, argument)
            value = True
        if name in values:
            raise CacheControlError(f"duplicate directive: {name!r}")
        values[name] = value

    return CacheControl(
        max_age=_optional_int(values.get("max-age")),
        s_maxage=_optional_int(values.get("s-maxage")),
        no_store=bool(values.get("no-store", False)),
        private=bool(values.get("private", False)),
        public=bool(values.get("public", False)),
    )


def parse_cache_control_list(headers: Iterable[str | None]) -> CacheControl:
    """Parse several ``Cache-Control`` header values as one combined header.

    HTTP allows a header to be repeated; the field values are equivalent to a
    single comma-separated list, so they are joined before parsing.  Duplicate
    directives across the values are rejected, exactly as within one value.
    """
    if isinstance(headers, (str, bytes)):
        raise CacheControlError("headers must be an iterable of strings, not a string")
    parts: list[str] = []
    for header in headers:
        if header is None:
            continue
        if not isinstance(header, str):
            raise CacheControlError(
                f"header must be a string or None, got {type(header).__name__}"
            )
        if header.strip():
            parts.append(header)
    return parse_cache_control(", ".join(parts))


def _split_directive(raw_directive: str) -> tuple[str, str | None]:
    """Split ``name[=argument]`` into a lowercase name and optional argument."""
    text = raw_directive.strip()
    if not text:
        raise CacheControlError("empty directive in Cache-Control header")
    name, separator, argument = text.partition("=")
    name = name.strip().lower()
    if not name:
        raise CacheControlError(f"directive without a name: {raw_directive.strip()!r}")
    if name not in KNOWN_DIRECTIVES:
        raise CacheControlError(f"unsupported directive: {name!r}")
    if not separator:
        return name, None
    return name, argument.strip()


def _parse_delta_seconds(name: str, argument: str | None) -> int:
    """Validate and convert a ``delta-seconds`` argument for ``name``."""
    if argument is None:
        raise CacheControlError(f"directive {name!r} requires a value")
    if not argument:
        raise CacheControlError(f"directive {name!r} has an empty value")
    if not argument.isdigit() or not argument.isascii():
        raise CacheControlError(
            f"directive {name!r} requires a non-negative integer, got {argument!r}"
        )
    value = int(argument)
    if value > _MAX_DELTA_SECONDS:
        raise CacheControlError(
            f"directive {name!r} exceeds the maximum of {_MAX_DELTA_SECONDS} seconds"
        )
    return value


def _reject_argument(name: str, argument: str | None) -> None:
    """Raise if a flag directive was given an argument."""
    if argument is not None:
        raise CacheControlError(f"directive {name!r} does not take a value")


def _optional_int(value: int | bool | None) -> int | None:
    """Return ``value`` as an ``int`` or ``None`` when the directive is absent."""
    return None if value is None else int(value)

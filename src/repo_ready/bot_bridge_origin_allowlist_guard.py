"""Strict origin allowlist for outbound bot bridge requests.

A bot bridge relays events for a public repo or private repo to external
endpoints.  :class:`OriginAllowlist` holds the exact ``(scheme, host, port)``
origins the bridge may contact, and :meth:`OriginAllowlist.check_url` rejects
any URL whose origin is not listed.  Matching is exact: there are no
wildcards, no subdomain matching and no scheme upgrades, although an explicit
default port (``https://host:443``) equals the implicit one.

URLs are parsed strictly and rejected with :class:`OriginRejectedError` when
they carry credentials (any ``user@`` or ``user:pass@`` part), contain
whitespace, control characters, backslashes or non-ASCII text, use an
unsupported scheme, or have a malformed host or port.  Redirects are never
followed: :func:`assert_not_redirect` rejects any 3xx response or response
carrying a ``Location`` header, so a listed origin cannot bounce the bridge
somewhere else.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_PORTS: Mapping[str, int] = {"http": 80, "https": 443, "ws": 80, "wss": 443}

REASON_MALFORMED_URL = "malformed_url"
REASON_UNSUPPORTED_SCHEME = "unsupported_scheme"
REASON_CREDENTIALS = "credentials"
REASON_INVALID_HOST = "invalid_host"
REASON_INVALID_PORT = "invalid_port"
REASON_NOT_ALLOWED = "origin_not_allowed"
REASON_REDIRECT = "redirect"

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_MAX_HOST_LENGTH = 253
_MAX_PORT = 65535


class OriginGuardError(ValueError):
    """Raised for malformed allowlist configuration."""


class OriginRejectedError(OriginGuardError):
    """Raised when a URL or response is refused; ``reason`` is a stable code."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


@dataclass(frozen=True, order=True)
class Origin:
    """A normalized ``(scheme, host, port)`` triple.

    The scheme and host are lowercased, a trailing dot on the host is dropped,
    IP literals take their canonical form (IPv6 without brackets) and a
    missing port becomes the scheme default.  Invalid parts raise
    :class:`OriginRejectedError`.
    """

    scheme: str
    host: str
    port: int | None = None

    def __post_init__(self) -> None:
        scheme = _normalize_scheme(self.scheme)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "host", _normalize_host(self.host))
        port = DEFAULT_PORTS[scheme] if self.port is None else self.port
        object.__setattr__(self, "port", _validate_port(port))

    def serialize(self) -> str:
        """Return the origin as text, omitting the scheme's default port."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        if self.port == DEFAULT_PORTS[self.scheme]:
            return f"{self.scheme}://{host}"
        return f"{self.scheme}://{host}:{self.port}"


def parse_url_origin(url: object) -> Origin:
    """Return the origin of ``url`` or raise :class:`OriginRejectedError`."""
    if not isinstance(url, str) or not url:
        raise OriginRejectedError(REASON_MALFORMED_URL, "URL must be a non-empty string")
    if not url.isascii() or "\\" in url or any(
        char.isspace() or not char.isprintable() for char in url
    ):
        raise OriginRejectedError(
            REASON_MALFORMED_URL,
            f"URL contains whitespace, control, backslash or non-ASCII characters: {url!r}",
        )
    try:
        parts = urlsplit(url)
    except ValueError as error:
        raise OriginRejectedError(REASON_MALFORMED_URL, f"{error}: {url!r}") from None
    scheme = _normalize_scheme(parts.scheme)
    if not url[len(parts.scheme) + 1 :].startswith("//") or not parts.netloc:
        raise OriginRejectedError(REASON_INVALID_HOST, f"URL has no host: {url!r}")
    if "@" in parts.netloc:
        raise OriginRejectedError(REASON_CREDENTIALS, f"URL carries credentials: {url!r}")
    host, port = _split_netloc(parts.netloc)
    return Origin(scheme, host, port)


def parse_origin(text: object) -> Origin:
    """Parse an allowlist entry such as ``https://hooks.example.com:8443``.

    The entry must be a bare origin: an optional trailing ``/`` is allowed,
    but any path, query or fragment raises :class:`OriginGuardError`.
    """
    if not isinstance(text, str):
        raise OriginGuardError(f"allowlist entry must be a string, got {type(text).__name__}")
    origin = parse_url_origin(text)
    parts = urlsplit(text)
    if parts.path not in ("", "/") or "?" in text or "#" in text:
        raise OriginGuardError(f"allowlist entry must be a bare origin: {text!r}")
    return origin


class OriginAllowlist:
    """An immutable set of exact origins the bot bridge may contact."""

    def __init__(self, origins: Iterable[Origin | str]) -> None:
        if isinstance(origins, str):
            raise OriginGuardError("origins must be an iterable of origins, not a string")
        normalized: set[Origin] = set()
        for entry in origins:
            if isinstance(entry, Origin):
                normalized.add(entry)
            elif isinstance(entry, str):
                normalized.add(parse_origin(entry))
            else:
                raise OriginGuardError(
                    f"allowlist entries must be Origin or str, got {type(entry).__name__}"
                )
        if not normalized:
            raise OriginGuardError("allowlist must contain at least one origin")
        self._origins = frozenset(normalized)

    @property
    def origins(self) -> tuple[Origin, ...]:
        """The allowed origins in sorted order."""
        return tuple(sorted(self._origins))

    def check_url(self, url: object) -> Origin:
        """Return the origin of ``url`` if allowed, else raise :class:`OriginRejectedError`."""
        origin = parse_url_origin(url)
        if origin not in self._origins:
            raise OriginRejectedError(
                REASON_NOT_ALLOWED, f"origin {origin.serialize()} is not allowlisted"
            )
        return origin

    def is_allowed(self, url: object) -> bool:
        """Return whether ``url`` passes :meth:`check_url`."""
        try:
            self.check_url(url)
        except OriginRejectedError:
            return False
        return True


def assert_not_redirect(status: int, headers: Mapping[str, str] | None = None) -> None:
    """Raise :class:`OriginRejectedError` if a response is a redirect.

    Any 3xx status, or any status with a ``Location`` header (matched
    case-insensitively), is refused.  ``status`` must be an ``int`` in
    100-599; anything else raises :class:`OriginGuardError`.
    """
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise OriginGuardError(f"status must be an HTTP status code, got {status!r}")
    if 300 <= status <= 399:
        raise OriginRejectedError(REASON_REDIRECT, f"redirect status {status} refused")
    if headers is not None and any(name.lower() == "location" for name in headers):
        raise OriginRejectedError(
            REASON_REDIRECT, f"Location header on status {status} refused"
        )


def _normalize_scheme(scheme: object) -> str:
    if not isinstance(scheme, str) or scheme.lower() not in DEFAULT_PORTS:
        raise OriginRejectedError(
            REASON_UNSUPPORTED_SCHEME,
            f"scheme must be one of {sorted(DEFAULT_PORTS)}, got {scheme!r}",
        )
    return scheme.lower()


def _normalize_host(host: object) -> str:
    if not isinstance(host, str) or not host:
        raise OriginRejectedError(REASON_INVALID_HOST, "host must be a non-empty string")
    text = host.lower()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if ":" in text:
        return _normalize_ipv6(text)
    try:
        return str(ipaddress.IPv4Address(text))
    except ValueError:
        pass
    if text.endswith("."):
        text = text[:-1]
    labels = text.split(".")
    if (
        len(text) > _MAX_HOST_LENGTH
        or not all(_LABEL.fullmatch(label) for label in labels)
        or labels[-1].isdigit()
    ):
        raise OriginRejectedError(REASON_INVALID_HOST, f"invalid host: {host!r}")
    return text


def _normalize_ipv6(text: str) -> str:
    if "%" in text:
        raise OriginRejectedError(REASON_INVALID_HOST, f"IPv6 zone ids are refused: {text!r}")
    try:
        return ipaddress.IPv6Address(text).compressed
    except ValueError:
        raise OriginRejectedError(REASON_INVALID_HOST, f"invalid IPv6 host: {text!r}") from None


def _validate_port(port: object) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= _MAX_PORT:
        raise OriginRejectedError(REASON_INVALID_PORT, f"invalid port: {port!r}")
    return port


def _split_netloc(netloc: str) -> tuple[str, int | None]:
    if netloc.startswith("["):
        end = netloc.find("]")
        if end == -1:
            raise OriginRejectedError(REASON_INVALID_HOST, f"unclosed IPv6 host: {netloc!r}")
        host, rest = netloc[: end + 1], netloc[end + 1 :]
        if rest and not rest.startswith(":"):
            raise OriginRejectedError(REASON_INVALID_HOST, f"invalid host: {netloc!r}")
        port_text = rest[1:] if rest else None
    elif ":" in netloc:
        host, _, port_text = netloc.partition(":")
    else:
        host, port_text = netloc, None
    if port_text is None:
        return host, None
    if not port_text.isdigit() or port_text != str(int(port_text)):
        raise OriginRejectedError(REASON_INVALID_PORT, f"invalid port: {port_text!r}")
    return host, _validate_port(int(port_text))

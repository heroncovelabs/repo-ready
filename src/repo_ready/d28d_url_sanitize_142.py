"""Validate and normalize HTTP/HTTPS URLs (variant d28d-142).

``sanitize_url`` accepts a single URL string and returns a ``SanitizedUrl``
whose ``url`` property is the canonical form:

- scheme must be ``http`` or ``https`` (lower-cased);
- userinfo (``user:pass@``) is rejected;
- host is lower-cased, must be an ASCII hostname or an IP literal, and must
  match ``allowed_hosts`` when that allowlist is given;
- hosts that resolve to private, loopback, link-local, multicast, reserved or
  unspecified addresses (SSRF targets, including ``localhost``) are rejected
  unless ``allow_private`` is true; decimal/octal/hex IPv4 spellings such as
  ``2130706433`` or ``0x7f.1`` are interpreted as IPv4 before this check;
- default ports (80 for http, 443 for https) are dropped; ports must be 1-65535;
- dot segments in the path are resolved; an empty path becomes ``/``;
- query pairs are sorted by (name, value) and re-encoded; the fragment is dropped.

Malformed input raises ``UrlSanitizeError`` (a ``ValueError``); a value of the
wrong Python type raises ``TypeError``. Only the standard library is used.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit

__all__ = [
    "MAX_URL_LENGTH",
    "SanitizedUrl",
    "UrlSanitizeError",
    "sanitize_url",
]

MAX_URL_LENGTH = 2048
_MAX_HOST_LENGTH = 253
_MAX_PORT = 65535
_DEFAULT_PORTS = {"http": 80, "https": 443}
_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_LEGACY_IPV4_RE = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+)){0,3}")
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy argument is malformed or disallowed."""


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated, normalized HTTP(S) URL split into its components.

    ``port`` is ``None`` when the URL uses the scheme's default port.
    ``query`` is a tuple of (name, value) pairs sorted in ascending order.
    """

    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]

    @property
    def url(self) -> str:
        """Canonical URL string built from the components."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        authority = host if self.port is None else f"{host}:{self.port}"
        result = f"{self.scheme}://{authority}{self.path}"
        if self.query:
            result += "?" + urlencode(self.query)
        return result

    def __str__(self) -> str:
        return self.url


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _normalize_allowlist(allowed_hosts: object) -> frozenset[str] | None:
    if allowed_hosts is None:
        return None
    if not isinstance(allowed_hosts, (list, tuple, set, frozenset)):
        raise TypeError(
            "allowed_hosts must be None or a list, tuple, set or frozenset of str, "
            f"not {type(allowed_hosts).__name__}"
        )
    if len(allowed_hosts) == 0:
        raise UrlSanitizeError("allowed_hosts must not be empty; pass None to allow any host")
    normalized: set[str] = set()
    for entry in allowed_hosts:
        if not isinstance(entry, str):
            raise TypeError(f"allowed_hosts entries must be str, not {type(entry).__name__}")
        host = _normalize_host(entry.strip().lower(), "allowed_hosts entry")
        normalized.add(host)
    return frozenset(normalized)


def _is_private_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_private_ip(ip.ipv4_mapped)
    if ip.version == 4 and ip in _CGNAT_NET:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _normalize_host(host: str, label: str) -> str:
    """Return the canonical hostname or IP literal, or raise."""
    if not host:
        raise UrlSanitizeError(f"{label} is empty")
    if len(host) > _MAX_HOST_LENGTH:
        raise UrlSanitizeError(f"{label} is longer than {_MAX_HOST_LENGTH} characters")
    if not host.isascii():
        raise UrlSanitizeError(f"{label} must be ASCII")
    if host.endswith("."):
        host = host[:-1]
    if not host:
        raise UrlSanitizeError(f"{label} is empty")
    if ":" in host:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise UrlSanitizeError(f"{label} is not a valid IPv6 address") from exc
        return ip.compressed
    if _LEGACY_IPV4_RE.fullmatch(host):
        try:
            return socket.inet_ntoa(socket.inet_aton(host))
        except OSError as exc:
            raise UrlSanitizeError(f"{label} is not a valid IPv4 address") from exc
    labels = host.split(".")
    if not all(_LABEL_RE.fullmatch(part) for part in labels):
        raise UrlSanitizeError(f"{label} is not a valid hostname")
    return host


def _is_disallowed_name(host: str) -> bool:
    return host == "localhost" or host.endswith(".localhost")


def _resolve_path(path: str) -> str:
    if not path:
        return "/"
    segments = path.split("/")[1:]
    out: list[str] = []
    last_index = len(segments) - 1
    for index, segment in enumerate(segments):
        is_last = index == last_index
        if segment == ".":
            if is_last:
                out.append("")
        elif segment == "..":
            if out:
                out.pop()
            if is_last:
                out.append("")
        else:
            out.append(segment)
    return "/" + "/".join(out)


def _parse_port(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or len(text) > 5:
        raise UrlSanitizeError("port must be a decimal number")
    port = int(text)
    if not 1 <= port <= _MAX_PORT:
        raise UrlSanitizeError(f"port must be between 1 and {_MAX_PORT}")
    return port


def sanitize_url(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    allow_private: bool = False,
) -> SanitizedUrl:
    """Validate ``url`` and return its normalized form.

    ``allowed_hosts`` is ``None`` (any host) or a non-empty list, tuple, set or
    frozenset of hostnames/IP literals that must match exactly, case-insensitively.
    ``allow_private`` must be a bool; when false, private and loopback targets
    (including ``localhost``) are rejected.
    """
    _check_str("url", url)
    if not isinstance(allow_private, bool):
        raise TypeError(f"allow_private must be a bool, not {type(allow_private).__name__}")
    allowlist = _normalize_allowlist(allowed_hosts)

    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > MAX_URL_LENGTH:
        raise UrlSanitizeError(f"url is longer than {MAX_URL_LENGTH} characters")
    if not url.isascii():
        raise UrlSanitizeError("url must be ASCII")
    if any(ord(ch) < 0x21 or ord(ch) == 0x7F or ch == "\\" for ch in url):
        raise UrlSanitizeError("url contains whitespace, control or backslash characters")

    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise UrlSanitizeError("url could not be parsed") from exc

    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise UrlSanitizeError("url scheme must be http or https")
    if not parts.netloc:
        raise UrlSanitizeError("url has no host")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain userinfo")

    netloc = parts.netloc
    if netloc.startswith("["):
        end = netloc.find("]")
        if end == -1:
            raise UrlSanitizeError("url has an unclosed IPv6 literal")
        host_text = netloc[1:end]
        rest = netloc[end + 1 :]
        if rest and not rest.startswith(":"):
            raise UrlSanitizeError("url has unexpected text after IPv6 literal")
        port_text = rest[1:] if rest else ""
        if rest and not port_text:
            raise UrlSanitizeError("port must be a decimal number")
        if ":" in host_text and "%" in host_text:
            raise UrlSanitizeError("IPv6 zone identifiers are not allowed")
    else:
        if netloc.count(":") > 1:
            raise UrlSanitizeError("url has an invalid host")
        host_text, _, port_text = netloc.partition(":")
        if ":" in netloc and not port_text:
            raise UrlSanitizeError("port must be a decimal number")

    host = _normalize_host(host_text.lower(), "host")
    port: int | None = None
    if port_text:
        port = _parse_port(port_text)
        if port == _DEFAULT_PORTS[scheme]:
            port = None

    if allowlist is not None and host not in allowlist:
        raise UrlSanitizeError("host is not in allowed_hosts")

    if not allow_private:
        if _is_disallowed_name(host):
            raise UrlSanitizeError("host is a local name")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and _is_private_ip(ip):
            raise UrlSanitizeError("host is a private or reserved address")

    pairs = sorted(parse_qsl(parts.query, keep_blank_values=True))
    path = _resolve_path(parts.path)
    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=path,
        query=tuple(pairs),
    )

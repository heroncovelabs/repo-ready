"""Validate and normalize HTTP/HTTPS URLs (variant d28d-072).

``sanitize_url`` accepts a single URL string and returns a :class:`SanitizedUrl`
in canonical form, or raises :class:`UrlSanitizeError` explaining why the URL
was rejected.  Normalization is deterministic:

* the scheme and host are lowercased, a trailing dot on the host is dropped and
  internationalized hosts are IDNA-encoded;
* default ports (80 for ``http``, 443 for ``https``) are removed;
* an empty path becomes ``/`` and ``.``/``..`` path segments are resolved;
* query parameters are sorted by key, then value, and re-encoded;
* fragments are discarded.

URLs carrying credentials (``user:pass@host``) are always rejected.  Unless the
policy sets ``allow_private``, hosts that are non-global IP literals (loopback,
RFC 1918, link-local, ...), ``localhost`` names, and numeric host forms such as
``2130706433`` or ``0x7f.1`` are rejected to guard against SSRF.  When the
policy has ``allowed_hosts``, the host must match one entry exactly, or match a
``*.example.com`` wildcard entry as a strict subdomain.

``sanitize_urls`` applies the same rules to many inputs and reports accepted
URLs (deduplicated and sorted) separately from rejected ones (in input order).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_MAX_LENGTH = 2048
DEFAULT_PORTS = {"http": 80, "https": 443}

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:\d+|0x[0-9a-f]*)$")
_FORBIDDEN_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\]")
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` empty means any public host is accepted.
    """

    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if isinstance(self.allowed_hosts, str) or not isinstance(self.allowed_hosts, Iterable):
            raise UrlSanitizeError("allowed_hosts must be an iterable of host names")
        normalized = frozenset(_normalize_allowlist_entry(entry) for entry in self.allowed_hosts)
        object.__setattr__(self, "allowed_hosts", normalized)
        if not isinstance(self.allow_private, bool):
            raise UrlSanitizeError("allow_private must be a bool")
        if (
            not isinstance(self.max_length, int)
            or isinstance(self.max_length, bool)
            or self.max_length < 1
        ):
            raise UrlSanitizeError("max_length must be a positive integer")


@dataclass(frozen=True)
class SanitizedUrl:
    """A URL in canonical form together with its components."""

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Rejection:
    """An input that :func:`sanitize_urls` could not accept."""

    index: int
    value: object
    reason: str


@dataclass(frozen=True)
class SanitizeReport:
    """Outcome of :func:`sanitize_urls`."""

    accepted: tuple[SanitizedUrl, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    if policy is None:
        policy = SanitizePolicy()
    elif not isinstance(policy, SanitizePolicy):
        raise UrlSanitizeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise UrlSanitizeError(f"url must be a string, got {type(url).__name__}")
    url = url.strip()
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHAR_RE.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError(f"unsupported scheme: {parts.scheme or '(none)'}")
    if not parts.netloc:
        raise UrlSanitizeError("url has no host")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")

    host, ip = _normalize_host(parts.hostname or "", policy.allow_private)
    if policy.allowed_hosts and not _host_allowed(host, policy.allowed_hosts):
        raise UrlSanitizeError(f"host not in allowlist: {host}")

    if port == DEFAULT_PORTS[scheme]:
        port = None
    if port == 0:
        raise UrlSanitizeError("port 0 is not allowed")

    path = _remove_dot_segments(parts.path or "/")
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))

    netloc = f"[{host}]" if ip is not None and ip.version == 6 else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    canonical = f"{scheme}://{netloc}{path}"
    if query:
        canonical += "?" + urlencode(query, quote_via=quote)
    return SanitizedUrl(url=canonical, scheme=scheme, host=host, port=port, path=path, query=query)


def sanitize_urls(urls: Iterable[object], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every item in ``urls``, separating accepted from rejected inputs.

    Accepted URLs are deduplicated by canonical form and sorted; rejections keep
    their input order and index.
    """
    if isinstance(urls, (str, bytes)) or not isinstance(urls, Iterable):
        raise UrlSanitizeError("urls must be an iterable of strings")
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[Rejection] = []
    for index, value in enumerate(urls):
        try:
            result = sanitize_url(value, policy)  # type: ignore[arg-type]
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index=index, value=value, reason=str(exc)))
        else:
            accepted.setdefault(result.url, result)
    ordered = tuple(accepted[key] for key in sorted(accepted))
    return SanitizeReport(accepted=ordered, rejected=tuple(rejected))


def _normalize_host(
    raw: str, allow_private: bool
) -> tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Return the canonical host and its IP address when it is an IP literal."""
    if not raw:
        raise UrlSanitizeError("url has no host")
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        ip = None
    if ip is not None:
        if not allow_private and not _is_public_ip(ip):
            raise UrlSanitizeError(f"host is a non-public address: {ip}")
        return str(ip), ip

    host = _encode_hostname(raw)
    if not allow_private:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError(f"host is a local name: {host}")
        if _NUMERIC_LABEL_RE.match(host.rsplit(".", 1)[-1]):
            raise UrlSanitizeError(f"host is an ambiguous numeric address: {host}")
    return host, None


def _encode_hostname(raw: str) -> str:
    host = raw.lower().removesuffix(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host name: {raw}") from None
    if len(host) > _MAX_HOST_LENGTH:
        raise UrlSanitizeError(f"host name exceeds {_MAX_HOST_LENGTH} characters")
    if not all(_LABEL_RE.match(label) for label in host.split(".")):
        raise UrlSanitizeError(f"invalid host name: {raw}")
    return host


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _normalize_allowlist_entry(entry: object) -> str:
    if not isinstance(entry, str):
        raise UrlSanitizeError("allowed_hosts entries must be strings")
    wildcard = entry.startswith("*.")
    name = entry[2:] if wildcard else entry
    if not name:
        raise UrlSanitizeError(f"invalid allowlist entry: {entry!r}")
    try:
        host = str(ipaddress.ip_address(name))
    except ValueError:
        host = _encode_hostname(name)
    else:
        if wildcard:
            raise UrlSanitizeError(f"wildcard not allowed on IP entry: {entry!r}")
    return f"*.{host}" if wildcard else host


def _host_allowed(host: str, allowed: frozenset[str]) -> bool:
    if host in allowed:
        return True
    labels = host.split(".")
    return any(f"*.{'.'.join(labels[i:])}" in allowed for i in range(1, len(labels)))


def _remove_dot_segments(path: str) -> str:
    """Resolve ``.`` and ``..`` segments without escaping the root."""
    output: list[str] = []
    segments = path.split("/")[1:]
    for segment in segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    trailing = segments[-1] in (".", "..")
    return "/" + "/".join(output) + ("/" if trailing and output else "")

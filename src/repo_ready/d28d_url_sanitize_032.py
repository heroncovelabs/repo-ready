"""Validate and normalize HTTP/HTTPS URLs before they are fetched.

``sanitize_url`` turns one URL string into a ``SanitizedUrl`` or raises
``UrlSanitizeError``.  Normalization lowercases the scheme and host, drops
default ports, fragments and dot segments, and sorts query parameters so equal
URLs compare equal.  A ``SanitizePolicy`` restricts the accepted hosts and, by
default, rejects loopback, private, link-local and other non-global addresses
to guard against server-side request forgery (SSRF).  No DNS lookups are made,
so results depend on the input alone.

``sanitize_urls`` applies the same rules to a batch, returning the accepted
URLs deduplicated and sorted together with the reasons for every rejection.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048
MAX_HOST_LENGTH = 253
_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
# A final label that looks numeric is parsed as IPv4 by browsers and curl
# (``127.1``, ``0x7f.1``, ``2130706433``), so such hosts are never names.
_NUMERIC_LABEL = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f\\]")
_LOCAL_NAMES = ("localhost", "localhost.localdomain")


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules a URL must satisfy.

    ``allowed_hosts`` of ``None`` accepts any public host; otherwise the host
    must equal an entry, or be a subdomain of one when ``allow_subdomains``.
    """

    allowed_hosts: frozenset[str] | None = None
    allow_subdomains: bool = False
    allowed_schemes: frozenset[str] = frozenset(DEFAULT_PORTS)
    reject_private: bool = True
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if self.allowed_hosts is not None:
            if isinstance(self.allowed_hosts, str) or not isinstance(self.allowed_hosts, Iterable):
                raise UrlSanitizeError("allowed_hosts must be a collection of host names")
            hosts = frozenset(_normalize_host(host) for host in self.allowed_hosts)
            if not hosts:
                raise UrlSanitizeError("allowed_hosts must not be empty; use None to allow any host")
            object.__setattr__(self, "allowed_hosts", hosts)
        if isinstance(self.allowed_schemes, str) or not isinstance(self.allowed_schemes, Iterable):
            raise UrlSanitizeError("allowed_schemes must be a collection of schemes")
        schemes = frozenset(self.allowed_schemes)
        if not schemes or not schemes <= DEFAULT_PORTS.keys():
            raise UrlSanitizeError("allowed_schemes must be a non-empty subset of {'http', 'https'}")
        object.__setattr__(self, "allowed_schemes", schemes)
        for name in ("allow_subdomains", "reject_private"):
            if not isinstance(getattr(self, name), bool):
                raise UrlSanitizeError(f"{name} must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive int")

    def permits_host(self, host: str) -> bool:
        """Return whether ``host`` (already normalized) passes the allowlist."""
        if self.allowed_hosts is None:
            return True
        if host in self.allowed_hosts:
            return True
        return self.allow_subdomains and any(host.endswith("." + allowed) for allowed in self.allowed_hosts)


@dataclass(frozen=True, order=True)
class SanitizedUrl:
    """A validated URL; ``url`` is its canonical string form."""

    url: str
    scheme: str = field(compare=False)
    host: str = field(compare=False)
    port: int | None = field(compare=False)
    path: str = field(compare=False)
    query: tuple[tuple[str, str], ...] = field(compare=False)


@dataclass(frozen=True)
class Rejection:
    """A batch entry that failed validation, identified by its input position."""

    index: int
    value: object
    reason: str


@dataclass(frozen=True)
class SanitizeReport:
    """Outcome of ``sanitize_urls``: sorted unique URLs plus rejections in input order."""

    accepted: tuple[SanitizedUrl, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its normalized form."""
    policy = SanitizePolicy() if policy is None else policy
    if not isinstance(policy, SanitizePolicy):
        raise TypeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise UrlSanitizeError(f"url must be a str, not {type(url).__name__}")
    url = url.strip()
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHARS.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise UrlSanitizeError(f"scheme {scheme or '(none)'!r} is not allowed")
    if "@" in parts.netloc:
        raise UrlSanitizeError("credentials in urls are not allowed")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    if port == 0:
        raise UrlSanitizeError("port 0 is not allowed")

    host = _normalize_host(parts.hostname)
    ip = _parse_ip(host)
    if policy.reject_private and _is_private(host, ip):
        raise UrlSanitizeError(f"host {host!r} is not a public address")
    if not policy.permits_host(host):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")

    if port == DEFAULT_PORTS[scheme]:
        port = None
    path = _remove_dot_segments(parts.path)
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))

    netloc = f"[{host}]" if ip is not None and ip.version == 6 else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    canonical = f"{scheme}://{netloc}{path}"
    if query:
        canonical = f"{canonical}?{urlencode(query)}"
    return SanitizedUrl(url=canonical, scheme=scheme, host=host, port=port, path=path, query=query)


def sanitize_urls(urls: Iterable[object], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every entry of ``urls``, collecting failures instead of raising."""
    if isinstance(urls, (str, bytes)) or not isinstance(urls, Iterable):
        raise TypeError("urls must be an iterable of strings")
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[Rejection] = []
    for index, value in enumerate(urls):
        try:
            result = sanitize_url(value, policy)  # type: ignore[arg-type]
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index=index, value=value, reason=str(exc)))
        else:
            accepted.setdefault(result.url, result)
    return SanitizeReport(accepted=tuple(sorted(accepted.values())), rejected=tuple(rejected))


def _normalize_host(host: object) -> str:
    """Lowercase ``host``, IDNA-encode it and check it is a valid name or IP."""
    if not isinstance(host, str):
        raise UrlSanitizeError(f"host must be a str, not {type(host).__name__}")
    host = host.strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    ip = _parse_ip(host)
    if ip is not None:
        return str(ip)
    host = host.removesuffix(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"host {host!r} is not a valid domain name") from None
    labels = host.split(".")
    if len(host) > MAX_HOST_LENGTH or not all(_LABEL.match(label) for label in labels):
        raise UrlSanitizeError(f"host {host!r} is not a valid domain name")
    if _NUMERIC_LABEL.match(labels[-1]):
        raise UrlSanitizeError(f"host {host!r} is an ambiguous numeric address")
    return host


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _is_private(host: str, ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None) -> bool:
    if ip is None:
        return host in _LOCAL_NAMES or host.endswith(".localhost")
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def _remove_dot_segments(path: str) -> str:
    """Resolve ``.`` and ``..`` segments (RFC 3986 section 5.2.4); empty becomes ``/``."""
    output: list[str] = []
    segments = path.split("/")[1:] if path.startswith("/") else path.split("/")
    for segment in segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments and segments[-1] in (".", ".."):
        output.append("")
    return "/" + "/".join(output)

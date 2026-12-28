"""Validate and normalize HTTP/HTTPS URLs (variant d28d-092).

:func:`sanitize_url` turns an untrusted URL string into a canonical
:class:`SanitizedUrl` or raises :class:`UrlSanitizeError`:

- only the schemes in :attr:`SanitizePolicy.allowed_schemes` are accepted and
  embedded credentials (``user:pass@``) are always rejected;
- the host is lower-cased, stripped of a trailing dot and IDNA-encoded; when an
  allowlist is configured the host must match it (optionally by subdomain);
- with :attr:`SanitizePolicy.reject_private` (the default) any IP literal that
  is not globally routable, ``localhost`` names and ambiguous numeric hosts
  such as ``127.1`` or ``2130706433`` are rejected to prevent SSRF;
- default ports are dropped, dot segments are removed from the path, query
  parameters are sorted by ``(key, value)`` and the fragment is discarded.

:func:`sanitize_many` applies the same rules to a batch and reports accepted
URLs de-duplicated and sorted, and rejected records in input order.  Only the
standard library is used and no network lookups are performed.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\]")
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    An empty ``allowed_hosts`` accepts any public host.  Hosts are normalized
    and stored sorted so equal policies compare equal.
    """

    allowed_hosts: tuple[str, ...] = ()
    allow_subdomains: bool = False
    allowed_schemes: tuple[str, ...] = ("http", "https")
    reject_private: bool = True
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        for name in ("allow_subdomains", "reject_private"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int):
            raise TypeError("max_length must be an int")
        if self.max_length < 1:
            raise UrlSanitizeError("max_length must be positive")

        schemes = _string_tuple(self.allowed_schemes, "allowed_schemes")
        if not schemes:
            raise UrlSanitizeError("allowed_schemes must not be empty")
        for scheme in schemes:
            if scheme.lower() not in DEFAULT_PORTS:
                raise UrlSanitizeError(f"unsupported scheme in policy: {scheme!r}")
        hosts = _string_tuple(self.allowed_hosts, "allowed_hosts")

        object.__setattr__(self, "allowed_schemes", tuple(sorted({s.lower() for s in schemes})))
        object.__setattr__(self, "allowed_hosts", tuple(sorted({_normalize_host(h) for h in hosts})))


@dataclass(frozen=True)
class SanitizedUrl:
    """Canonical form of an accepted URL."""

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Rejection:
    """A batch record that failed validation."""

    index: int
    value: object
    reason: str


@dataclass(frozen=True)
class BatchResult:
    """Result of :func:`sanitize_many`."""

    accepted: tuple[SanitizedUrl, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(raw: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``raw`` against ``policy`` and return its canonical form."""
    if not isinstance(raw, str):
        raise TypeError("url must be a string")
    if policy is None:
        policy = SanitizePolicy()
    elif not isinstance(policy, SanitizePolicy):
        raise TypeError("policy must be a SanitizePolicy")

    text = raw.strip()
    if not text:
        raise UrlSanitizeError("url is empty")
    if len(text) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHARS_RE.search(text):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise UrlSanitizeError(f"scheme not allowed: {scheme or '(none)'!r}")
    if parts.username is not None or parts.password is not None:
        raise UrlSanitizeError("credentials in url are not allowed")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    if port == 0:
        raise UrlSanitizeError("port 0 is not allowed")

    host = _normalize_host(parts.hostname)
    if policy.reject_private:
        _reject_private_host(host)
    if policy.allowed_hosts and not _host_allowed(host, policy):
        raise UrlSanitizeError(f"host not allowed: {host!r}")

    if port == DEFAULT_PORTS[scheme]:
        port = None
    path = _remove_dot_segments(parts.path or "/")
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))

    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    url = urlunsplit((scheme, netloc, path, urlencode(query, quote_via=quote), ""))
    return SanitizedUrl(url=url, scheme=scheme, host=host, port=port, path=path, query=query)


def sanitize_many(raws: Iterable[object], policy: SanitizePolicy | None = None) -> BatchResult:
    """Sanitize every record in ``raws`` without stopping at the first failure.

    Accepted URLs are de-duplicated by canonical form and sorted by it;
    rejections keep their input index and order.
    """
    if isinstance(raws, (str, bytes)):
        raise TypeError("raws must be an iterable of strings, not a single string")
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[Rejection] = []
    for index, raw in enumerate(raws):
        if not isinstance(raw, str):
            rejected.append(Rejection(index, raw, "url must be a string"))
            continue
        try:
            result = sanitize_url(raw, policy)
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index, raw, str(exc)))
            continue
        accepted.setdefault(result.url, result)
    return BatchResult(
        accepted=tuple(accepted[url] for url in sorted(accepted)),
        rejected=tuple(rejected),
    )


def _string_tuple(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list, frozenset, set)):
        raise TypeError(f"{name} must be a tuple or list of strings")
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"{name} must contain only strings")
    return tuple(values)


def _normalize_host(host: str) -> str:
    """Return the lower-case ASCII form of ``host`` or raise."""
    text = host.strip().lower()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text:
        raise UrlSanitizeError("host is empty")
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        pass
    text = text.removesuffix(".")
    try:
        ascii_host = text.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host: {host!r}") from None
    if len(ascii_host) > _MAX_HOST_LENGTH:
        raise UrlSanitizeError("host is too long")
    if not all(_LABEL_RE.match(label) for label in ascii_host.split(".")):
        raise UrlSanitizeError(f"invalid host: {host!r}")
    return ascii_host


def _reject_private_host(host: str) -> None:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError(f"host resolves locally: {host!r}") from None
        if host.rsplit(".", 1)[-1].isdigit():
            raise UrlSanitizeError(f"ambiguous numeric host: {host!r}") from None
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise UrlSanitizeError(f"non-public address not allowed: {host!r}")


def _host_allowed(host: str, policy: SanitizePolicy) -> bool:
    if host in policy.allowed_hosts:
        return True
    return policy.allow_subdomains and any(host.endswith("." + allowed) for allowed in policy.allowed_hosts)


def _remove_dot_segments(path: str) -> str:
    """Resolve ``.`` and ``..`` segments as in RFC 3986 section 5.2.4."""
    segments = path.split("/")
    output: list[str] = []
    for segment in segments[1:]:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments[-1] in (".", ".."):
        output.append("")
    return "/" + "/".join(output)

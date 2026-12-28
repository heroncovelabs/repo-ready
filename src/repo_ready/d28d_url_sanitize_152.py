"""Validate and normalize HTTP/HTTPS URLs (variant d28d-152).

:func:`sanitize_url` turns one untrusted URL string into a canonical
:class:`SanitizedUrl` or raises :class:`UrlSanitizeError`.  Normalization:

* surrounding whitespace is stripped; embedded whitespace or control
  characters are rejected;
* the scheme and host are lowercased, internationalized hosts are IDNA
  encoded and a trailing dot on the host is removed;
* the default port (80 for ``http``, 443 for ``https``) is dropped;
* dot segments are removed from the path, an empty path becomes ``/`` and
  percent escapes are upper-cased;
* query parameters are sorted by ``(key, value)`` and re-encoded;
* the fragment is always dropped.

Rejected outright: schemes other than those in the policy, credentials in
the authority (``user:pass@host``), malformed hosts or ports, hosts outside
the policy allowlist and, unless :attr:`SanitizePolicy.allow_private` is set,
loopback/private/link-local/reserved IP literals, ``localhost`` names and
ambiguous numeric hosts such as ``0x7f.1`` that resolvers may treat as IPv4.
Hostnames are never resolved, so the result is deterministic; callers that
fetch the URL must still guard against DNS rebinding.

:func:`sanitize_urls` applies the same rules to a batch and reports accepted
URLs (de-duplicated and sorted) separately from rejected records.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_PERCENT_RE = re.compile(r"%([0-9a-fA-F]{2})")
_BAD_PERCENT_RE = re.compile(r"%(?![0-9a-fA-F]{2})")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\]")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised for URLs or policies that fail validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` holds exact hosts (``example.com``) or wildcard entries
    (``*.example.com``, which matches subdomains but not the apex).  An empty
    allowlist accepts any host that passes the other checks.  Entries are
    normalized to sorted, de-duplicated lowercase values at construction.
    """

    allowed_hosts: tuple[str, ...] = ()
    allowed_schemes: tuple[str, ...] = ("http", "https")
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        schemes = _normalize_entries(self.allowed_schemes, "allowed_schemes")
        if not schemes:
            raise UrlSanitizeError("allowed_schemes must not be empty")
        unknown = [scheme for scheme in schemes if scheme not in DEFAULT_PORTS]
        if unknown:
            raise UrlSanitizeError(f"unsupported scheme(s): {', '.join(unknown)}")
        entries = _normalize_entries(self.allowed_hosts, "allowed_hosts")
        hosts = tuple(sorted({_normalize_allowlist_entry(entry) for entry in entries}))
        if not isinstance(self.allow_private, bool):
            raise UrlSanitizeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive integer")
        object.__setattr__(self, "allowed_schemes", schemes)
        object.__setattr__(self, "allowed_hosts", hosts)


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL split into its normalized components."""

    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]

    @property
    def url(self) -> str:
        """The canonical URL string."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        port = "" if self.port is None else f":{self.port}"
        query = f"?{urlencode(self.query, quote_via=quote)}" if self.query else ""
        return f"{self.scheme}://{host}{port}{self.path}{query}"

    def __str__(self) -> str:
        return self.url


@dataclass(frozen=True)
class RejectedUrl:
    """A batch record that failed validation, with its input position."""

    index: int
    value: object
    reason: str


@dataclass(frozen=True)
class SanitizeReport:
    """Result of :func:`sanitize_urls`."""

    accepted: tuple[SanitizedUrl, ...] = ()
    rejected: tuple[RejectedUrl, ...] = ()


def sanitize_url(raw: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``raw`` against ``policy`` and return its normalized form."""
    policy = SanitizePolicy() if policy is None else policy
    if not isinstance(policy, SanitizePolicy):
        raise TypeError("policy must be a SanitizePolicy")
    if not isinstance(raw, str):
        raise TypeError("url must be a string")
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
        raise UrlSanitizeError(f"scheme {scheme or '(none)'!r} is not allowed")
    if "@" in parts.netloc:
        raise UrlSanitizeError("credentials in url are not allowed")

    host = _normalize_host(parts.hostname or "", bracketed=parts.netloc.startswith("["))
    _check_host_allowed(host, policy)

    if port is not None and not 1 <= port <= 65535:
        raise UrlSanitizeError(f"port {port} is out of range")
    if port == DEFAULT_PORTS[scheme]:
        port = None

    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=_normalize_path(parts.path),
        query=_normalize_query(parts.query),
    )


def sanitize_urls(raws: Iterable[object], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every record in ``raws``.

    Accepted URLs are de-duplicated and sorted by canonical string; rejected
    records keep their input order and position.  Non-string records are
    reported as rejected rather than raised.
    """
    if isinstance(raws, (str, bytes)):
        raise TypeError("raws must be an iterable of URLs, not a single string")
    accepted: dict[str, SanitizedUrl] = {}
    rejected: list[RejectedUrl] = []
    for index, raw in enumerate(raws):
        if not isinstance(raw, str):
            rejected.append(RejectedUrl(index, raw, "url must be a string"))
            continue
        try:
            result = sanitize_url(raw, policy)
        except UrlSanitizeError as exc:
            rejected.append(RejectedUrl(index, raw, str(exc)))
            continue
        accepted.setdefault(result.url, result)
    return SanitizeReport(
        accepted=tuple(accepted[key] for key in sorted(accepted)),
        rejected=tuple(rejected),
    )


def _normalize_entries(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list, set, frozenset)):
        raise UrlSanitizeError(f"{name} must be a collection of strings")
    entries = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise UrlSanitizeError(f"{name} entries must be non-empty strings")
        entries.add(value.strip().lower())
    return tuple(sorted(entries))


def _normalize_allowlist_entry(entry: str) -> str:
    prefix, host = ("*.", entry[2:]) if entry.startswith("*.") else ("", entry)
    try:
        return prefix + _normalize_host(host, bracketed=False)
    except UrlSanitizeError as exc:
        raise UrlSanitizeError(f"invalid allowed_hosts entry {entry!r}: {exc}") from None


def _normalize_host(host: str, *, bracketed: bool) -> str:
    if not host:
        raise UrlSanitizeError("url has no host")
    if bracketed:
        try:
            return ipaddress.IPv6Address(host).compressed
        except ValueError:
            raise UrlSanitizeError(f"invalid IPv6 host {host!r}") from None
    if host.endswith("."):
        host = host[:-1]
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        pass
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host {host!r}") from None
    if len(host) > _MAX_HOST_LENGTH:
        raise UrlSanitizeError("host is too long")
    labels = host.split(".")
    if not all(_LABEL_RE.match(label) for label in labels):
        raise UrlSanitizeError(f"invalid host {host!r}")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        raise UrlSanitizeError(f"ambiguous numeric host {host!r}")
    return host


def _check_host_allowed(host: str, policy: SanitizePolicy) -> None:
    if not policy.allow_private and _is_private_host(host):
        raise UrlSanitizeError(f"host {host!r} is a private or reserved address")
    if policy.allowed_hosts and not any(_host_matches(host, entry) for entry in policy.allowed_hosts):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")


def _is_private_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return not address.is_global or address.is_multicast


def _host_matches(host: str, entry: str) -> bool:
    if entry.startswith("*."):
        return host.endswith(entry[1:])
    return host == entry


def _normalize_path(path: str) -> str:
    if _BAD_PERCENT_RE.search(path):
        raise UrlSanitizeError("path contains an invalid percent escape")
    output: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if path.split("/")[-1] in (".", ".."):
        output.append("")
    normalized = "/" + "/".join(output)
    normalized = quote(normalized, safe=_PATH_SAFE)
    return _PERCENT_RE.sub(lambda match: "%" + match.group(1).upper(), normalized)


def _normalize_query(query: str) -> tuple[tuple[str, str], ...]:
    if not query:
        return ()
    if _BAD_PERCENT_RE.search(query):
        raise UrlSanitizeError("query contains an invalid percent escape")
    pairs = parse_qsl(query, keep_blank_values=True)
    return tuple(sorted(pairs))

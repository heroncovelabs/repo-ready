"""Lint the egress domain allowlist of a sandboxed execution environment.

:func:`lintEgressAllowlist` takes the allowlist as a sequence of entries, each
a hostname (``api.example.com``), a leftmost-label wildcard
(``*.example.com``), an IP literal (``203.0.113.7``, ``2001:db8::1`` or
``[2001:db8::1]``) or a CIDR range (``198.51.100.0/24``). Hostnames are
compared case-insensitively and without a trailing dot. Every entry is checked
against these rules:

- ``invalid_entry`` (error): the entry is empty, carries a scheme, path, port
  or userinfo, has a malformed label, or is an all-numeric host that is not a
  valid IPv4 address (such as ``2130706433`` or ``0x7f.1``), which resolvers
  may silently read as an IP;
- ``wildcard_all`` (error): the entry is ``*`` or ``*.*`` and allows any host;
- ``wildcard_misplaced`` (error): ``*`` appears anywhere except as the whole
  leftmost label, as in ``api*.example.com`` or ``api.*.example.com``;
- ``wildcard_tld`` (error): the wildcard covers a whole top-level domain, as
  in ``*.com``;
- ``internal_ip`` (error): the IP literal or range reaches a private,
  loopback, link-local (including the cloud metadata address
  ``169.254.169.254``), multicast, reserved or unspecified address, letting
  the sandbox reach its host network;
- ``ip_literal`` (warning): a public IP literal or range, which bypasses
  hostname-based policy and is brittle when the address changes;
- ``duplicate_entry`` (warning): the entry repeats an earlier one;
- ``redundant_entry`` (warning): the entry is already covered by a wildcard
  elsewhere in the allowlist.

An entry reports at most one error; warnings are only checked for entries
without an error. Only the Python standard library is used and findings are
sorted by entry index and rule, so results are fully deterministic.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Union

__all__ = ["RULES", "EgressFinding", "lintEgressAllowlist"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same entry are reported.
RULES = (
    "invalid_entry",
    "wildcard_all",
    "wildcard_misplaced",
    "wildcard_tld",
    "internal_ip",
    "ip_literal",
    "duplicate_entry",
    "redundant_entry",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMERIC_LABEL = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)")
_MAX_HOSTNAME = 253

_Network = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]

# Ranges a sandbox must never reach: an allowlisted range overlapping any of
# these is reported, so wide ranges such as 0.0.0.0/0 are caught as well.
_INTERNAL_NETWORKS: tuple[_Network, ...] = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "0.0.0.0/8",  # "this" network and unspecified
        "10.0.0.0/8",  # private
        "100.64.0.0/10",  # carrier-grade NAT
        "127.0.0.0/8",  # loopback
        "169.254.0.0/16",  # link-local, including cloud metadata
        "172.16.0.0/12",  # private
        "192.0.0.0/24",  # protocol assignments
        "192.168.0.0/16",  # private
        "198.18.0.0/15",  # benchmarking
        "224.0.0.0/4",  # multicast
        "240.0.0.0/4",  # reserved and broadcast
        "::/127",  # unspecified and loopback
        "::ffff:0:0/96",  # IPv4-mapped, which can hide an internal IPv4 address
        "fc00::/7",  # unique local
        "fe80::/10",  # link-local
        "ff00::/8",  # multicast
    )
)


@dataclass(frozen=True)
class EgressFinding:
    """One allowlist problem: ``index`` is the 0-based position of ``entry``."""

    index: int
    entry: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_network(entry: str) -> _Network | None:
    """Return ``entry`` as an IP network, or ``None`` when it is not an IP literal."""
    candidate = entry
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        return ipaddress.ip_network(candidate, strict=True)
    except ValueError:
        return None


def _is_internal(network: _Network) -> bool:
    # Overlap is only defined between networks of the same IP version.
    return any(
        network.version == internal.version and network.overlaps(internal)  # type: ignore[arg-type]
        for internal in _INTERNAL_NETWORKS
    )


def _hostname_error(host: str) -> tuple[str, str] | None:
    """Return ``(rule, reason)`` for an invalid hostname or wildcard, else ``None``."""
    if host in ("*", "*.*"):
        return "wildcard_all", "allows egress to any host"
    labels = host.split(".")
    for position, label in enumerate(labels):
        if "*" in label and (position != 0 or label != "*"):
            return "wildcard_misplaced", "uses '*' outside the whole leftmost label"
    concrete = labels[1:] if labels[0] == "*" else labels
    if len(host) > _MAX_HOSTNAME or not all(_LABEL.fullmatch(label) for label in concrete):
        return "invalid_entry", "is not a valid hostname"
    if _NUMERIC_LABEL.fullmatch(labels[-1]):
        return "invalid_entry", "is an all-numeric host that may be read as an IP address"
    if labels[0] == "*" and len(concrete) < 2:
        return "wildcard_tld", f"covers the whole top-level domain .{concrete[0]}"
    return None


def _entry_error(entry: str) -> tuple[str, str] | None:
    if not entry:
        return "invalid_entry", "is empty"
    network = _parse_network(entry)
    if network is not None:
        if _is_internal(network):
            return "internal_ip", "reaches internal or non-routable addresses"
        return None
    if any(char.isspace() or char in "/:@?#[]" for char in entry):
        return "invalid_entry", "must be a bare host without scheme, port, path or userinfo"
    return _hostname_error(entry)


def _normalise(entry: str) -> str:
    stripped = entry.strip().lower()
    if stripped.endswith(".") and stripped != ".":
        stripped = stripped[:-1]
    network = _parse_network(stripped)
    return str(network) if network is not None else stripped


def _covering_wildcard(host: str, wildcards: Sequence[str]) -> str | None:
    for wildcard in wildcards:
        if wildcard != host and host.endswith(wildcard[1:]):
            return wildcard
    return None


def lintEgressAllowlist(entries: Sequence[str]) -> list[EgressFinding]:
    """Lint the egress allowlist ``entries`` of a sandboxed environment.

    Entries are normalised (surrounding whitespace, case, a trailing dot and
    IP spelling) before they are checked. Findings are sorted by entry index
    and ``RULES`` order.

    Raises:
        TypeError: When ``entries`` is not a sequence of strings, or is a
            single string.
    """
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise TypeError("entries must be a sequence of allowlist entries")
    if not all(isinstance(entry, str) for entry in entries):
        raise TypeError("every allowlist entry must be a str")

    normalised = [_normalise(entry) for entry in entries]
    errors = [_entry_error(entry) for entry in normalised]
    wildcards = sorted(
        {entry for entry, error in zip(normalised, errors) if error is None and entry.startswith("*.")},
        key=lambda wildcard: (len(wildcard), wildcard),
    )

    findings = []
    seen: set[str] = set()
    for index, (raw, entry, error) in enumerate(zip(entries, normalised, errors)):
        if error is not None:
            rule, reason = error
            findings.append(EgressFinding(index, raw, rule, ERROR, f"entry {raw!r} {reason}"))
            continue
        network = _parse_network(entry)
        if network is not None:
            message = f"entry {raw!r} is an IP literal that bypasses hostname policy"
            findings.append(EgressFinding(index, raw, "ip_literal", WARNING, message))
        if entry in seen:
            message = f"entry {raw!r} repeats an earlier entry"
            findings.append(EgressFinding(index, raw, "duplicate_entry", WARNING, message))
        elif network is None:
            wildcard = _covering_wildcard(entry, wildcards)
            if wildcard is not None:
                message = f"entry {raw!r} is already covered by {wildcard}"
                findings.append(EgressFinding(index, raw, "redundant_entry", WARNING, message))
        seen.add(entry)
    return sorted(findings, key=lambda f: (f.index, _RULE_ORDER[f.rule]))

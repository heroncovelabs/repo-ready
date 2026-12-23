"""Coalesce IPv4 and IPv6 CIDR networks into minimal canonical prefix lists.

Adjacent and overlapping networks are merged into the smallest set of
prefixes covering exactly the same address space.  Output is deterministic:
IPv4 prefixes come first, then IPv6, each sorted by network address and then
prefix length, rendered in canonical compressed form (e.g. ``2001:db8::/32``).
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Union

IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
PrefixInput = Union[str, ipaddress.IPv4Network, ipaddress.IPv6Network]


class CidrCoalesceError(ValueError):
    """Raised when an input prefix is malformed or of an unsupported type."""


@dataclass(frozen=True)
class CoalescedPrefixes:
    """Coalesced prefixes split by address family."""

    ipv4: Tuple[ipaddress.IPv4Network, ...]
    ipv6: Tuple[ipaddress.IPv6Network, ...]

    def as_strings(self) -> List[str]:
        """Return all prefixes as canonical strings, IPv4 before IPv6."""
        return [str(net) for net in (*self.ipv4, *self.ipv6)]


def parse_prefix(value: PrefixInput, *, strict: bool = True) -> IPNetwork:
    """Parse a single CIDR prefix.

    Strings are stripped of surrounding whitespace.  A bare address is treated
    as a host prefix (``/32`` or ``/128``).  With ``strict=True`` a prefix with
    host bits set (e.g. ``10.0.0.1/24``) is rejected; otherwise it is masked
    down to its network address.
    """
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise CidrCoalesceError(
            f"unsupported prefix type {type(value).__name__}: {value!r}"
        )
    text = value.strip()
    if not text:
        raise CidrCoalesceError("empty prefix string")
    try:
        return ipaddress.ip_network(text, strict=strict)
    except ValueError as exc:
        raise CidrCoalesceError(f"invalid CIDR prefix {value!r}: {exc}") from exc


def coalesce_by_family(
    prefixes: Iterable[PrefixInput], *, strict: bool = True
) -> CoalescedPrefixes:
    """Merge adjacent and overlapping prefixes, grouped by address family."""
    if isinstance(prefixes, (str, bytes)):
        raise CidrCoalesceError(
            "prefixes must be an iterable of prefixes, not a string"
        )
    v4: List[ipaddress.IPv4Network] = []
    v6: List[ipaddress.IPv6Network] = []
    for item in prefixes:
        network = parse_prefix(item, strict=strict)
        if isinstance(network, ipaddress.IPv4Network):
            v4.append(network)
        else:
            v6.append(network)
    return CoalescedPrefixes(
        ipv4=tuple(sorted(ipaddress.collapse_addresses(v4))),
        ipv6=tuple(sorted(ipaddress.collapse_addresses(v6))),
    )


def coalesce_prefixes(
    prefixes: Iterable[PrefixInput], *, strict: bool = True
) -> List[str]:
    """Return the minimal canonical sorted list of prefixes as strings."""
    return coalesce_by_family(prefixes, strict=strict).as_strings()

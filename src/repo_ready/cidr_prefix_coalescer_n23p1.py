"""Coalesce IPv4 and IPv6 CIDR networks into minimal canonical prefix lists.

Adjacent and overlapping networks are merged per address family so that the
result is the smallest set of prefixes covering exactly the same addresses.
Output is deterministic: IPv4 prefixes are sorted ascending by network address
(then prefix length), followed by IPv6 prefixes in the same order.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Iterable, TypeVar, Union

IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
NetworkInput = Union[str, ipaddress.IPv4Network, ipaddress.IPv6Network]
_NetT = TypeVar("_NetT", ipaddress.IPv4Network, ipaddress.IPv6Network)


class CidrCoalesceError(ValueError):
    """Raised when an input value is not a valid CIDR network."""


@dataclass(frozen=True)
class CoalescedPrefixes:
    """Minimal sorted prefixes, split by address family."""

    ipv4: tuple[ipaddress.IPv4Network, ...]
    ipv6: tuple[ipaddress.IPv6Network, ...]

    def as_strings(self) -> list[str]:
        """Return all prefixes as CIDR strings, IPv4 first then IPv6."""
        return [str(net) for net in (*self.ipv4, *self.ipv6)]


def parse_network(value: NetworkInput, *, strict: bool = True) -> IPNetwork:
    """Parse ``value`` into an IPv4 or IPv6 network.

    Strings are stripped of surrounding whitespace. A bare address is treated
    as a host prefix (``/32`` or ``/128``). With ``strict=True`` a network with
    host bits set (for example ``10.0.0.1/24``) is rejected; with
    ``strict=False`` the host bits are masked off.

    Raises:
        TypeError: if ``value`` is neither a string nor a network object.
        CidrCoalesceError: if the string is empty or not a valid network.
    """
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise TypeError(
            f"expected a CIDR string or ip network, got {type(value).__name__}"
        )
    text = value.strip()
    if not text:
        raise CidrCoalesceError("empty CIDR value")
    try:
        return ipaddress.ip_network(text, strict=strict)
    except ValueError as exc:
        raise CidrCoalesceError(f"invalid CIDR network {value!r}: {exc}") from exc


def coalesce(
    networks: Iterable[NetworkInput], *, strict: bool = True
) -> CoalescedPrefixes:
    """Merge adjacent and overlapping networks into minimal sorted prefixes.

    Raises:
        TypeError: if ``networks`` is a single string or contains non-network
            values.
        CidrCoalesceError: if any value is not a valid CIDR network; the
            message includes the zero-based index of the offending item.
    """
    if isinstance(networks, (str, bytes)):
        raise TypeError("networks must be an iterable of CIDR values, not a string")
    ipv4: list[ipaddress.IPv4Network] = []
    ipv6: list[ipaddress.IPv6Network] = []
    for index, value in enumerate(networks):
        try:
            network = parse_network(value, strict=strict)
        except CidrCoalesceError as exc:
            raise CidrCoalesceError(f"item {index}: {exc}") from exc
        except TypeError as exc:
            raise TypeError(f"item {index}: {exc}") from exc
        if isinstance(network, ipaddress.IPv4Network):
            ipv4.append(network)
        else:
            ipv6.append(network)
    return CoalescedPrefixes(
        ipv4=tuple(_sorted_collapse(ipv4)),
        ipv6=tuple(_sorted_collapse(ipv6)),
    )


def coalesce_strings(
    networks: Iterable[NetworkInput], *, strict: bool = True
) -> list[str]:
    """Return the coalesced prefixes as CIDR strings, IPv4 first then IPv6."""
    return coalesce(networks, strict=strict).as_strings()


def _sorted_collapse(networks: list[_NetT]) -> list[_NetT]:
    # collapse_addresses yields a minimal covering set; sort for a stable order.
    return sorted(ipaddress.collapse_addresses(networks))

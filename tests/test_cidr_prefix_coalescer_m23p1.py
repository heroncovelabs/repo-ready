import ipaddress
import unittest

from repo_ready.cidr_prefix_coalescer_m23p1 import (
    CidrCoalesceError,
    coalesce_cidrs,
    coalesce_networks,
    parse_network,
)


class TestParseNetwork(unittest.TestCase):
    def test_parses_ipv4_and_ipv6_strings(self) -> None:
        self.assertEqual(
            parse_network("10.0.0.0/8"), ipaddress.IPv4Network("10.0.0.0/8")
        )
        self.assertEqual(
            parse_network("2001:db8::/32"), ipaddress.IPv6Network("2001:db8::/32")
        )

    def test_bare_addresses_become_host_prefixes(self) -> None:
        self.assertEqual(parse_network("192.0.2.1").prefixlen, 32)
        self.assertEqual(parse_network("2001:db8::1").prefixlen, 128)

    def test_strips_surrounding_whitespace(self) -> None:
        self.assertEqual(
            parse_network("  10.0.0.0/24\n"), ipaddress.IPv4Network("10.0.0.0/24")
        )

    def test_network_objects_pass_through(self) -> None:
        net = ipaddress.IPv6Network("2001:db8::/48")
        self.assertIs(parse_network(net), net)

    def test_host_bits_rejected_when_strict(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, "10.0.0.1/24"):
            parse_network("10.0.0.1/24")

    def test_host_bits_masked_when_not_strict(self) -> None:
        self.assertEqual(
            parse_network("10.0.0.1/24", strict=False),
            ipaddress.IPv4Network("10.0.0.0/24"),
        )

    def test_malformed_strings_rejected(self) -> None:
        for bad in ["", "   ", "10.0.0.0/33", "2001:db8::/129", "300.1.1.1",
                    "not-an-ip", "10.0.0.0/", "10.0.0.0/-1", "::g/64"]:
            with self.subTest(bad=bad):
                with self.assertRaises(CidrCoalesceError):
                    parse_network(bad)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_network("bogus")

    def test_unsupported_types_rejected(self) -> None:
        for bad in [None, 167772160, 1.5, b"10.0.0.0/8", True,
                    ipaddress.IPv4Address("10.0.0.1")]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_network(bad)  # type: ignore[arg-type]


class TestCoalesce(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(coalesce_cidrs([]), [])
        self.assertEqual(coalesce_networks(iter(())), [])

    def test_single_network_is_canonicalised(self) -> None:
        self.assertEqual(coalesce_cidrs(["2001:0DB8:0000::/32"]), ["2001:db8::/32"])

    def test_adjacent_ipv4_merge(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.0/24", "10.0.1.0/24"]), ["10.0.0.0/23"]
        )

    def test_adjacent_but_misaligned_do_not_merge(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.1.0/24", "10.0.2.0/24"]),
            ["10.0.1.0/24", "10.0.2.0/24"],
        )

    def test_cascading_merge(self) -> None:
        self.assertEqual(
            coalesce_cidrs(
                ["10.0.0.0/25", "10.0.0.128/25", "10.0.1.0/24", "10.0.2.0/23"]
            ),
            ["10.0.0.0/22"],
        )

    def test_overlapping_and_nested_networks(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.0/8", "10.1.2.0/24", "10.255.255.255"]),
            ["10.0.0.0/8"],
        )

    def test_duplicates_removed(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["192.0.2.0/24", "192.0.2.0/24"]), ["192.0.2.0/24"]
        )

    def test_host_addresses_merge(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["192.0.2.0", "192.0.2.1", "192.0.2.2", "192.0.2.3"]),
            ["192.0.2.0/30"],
        )

    def test_adjacent_ipv6_merge(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["2001:db8::/33", "2001:db8:8000::/33"]),
            ["2001:db8::/32"],
        )

    def test_overlapping_ipv6(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["2001:db8::/32", "2001:db8:1::/48", "2001:db8::1"]),
            ["2001:db8::/32"],
        )

    def test_mixed_families_ipv4_first_and_sorted(self) -> None:
        result = coalesce_cidrs(
            ["2001:db8:1::/48", "192.168.0.0/16", "2001:db8::/48", "10.0.0.0/8"]
        )
        self.assertEqual(
            result,
            ["10.0.0.0/8", "192.168.0.0/16", "2001:db8::/47"],
        )

    def test_families_are_coalesced_independently(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["0.0.0.0/1", "128.0.0.0/1", "::/1", "8000::/1"]),
            ["0.0.0.0/0", "::/0"],
        )

    def test_full_address_space(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["0.0.0.0/0", "10.0.0.0/8"]), ["0.0.0.0/0"]
        )

    def test_order_independent_and_deterministic(self) -> None:
        inputs = [
            "10.0.3.0/24", "2001:db8::/48", "10.0.0.0/24", "172.16.0.0/12",
            "10.0.1.0/24", "2001:db8:1::/48", "10.0.2.0/24", "fe80::/10",
        ]
        expected = ["10.0.0.0/22", "172.16.0.0/12", "2001:db8::/47", "fe80::/10"]
        self.assertEqual(coalesce_cidrs(inputs), expected)
        self.assertEqual(coalesce_cidrs(list(reversed(inputs))), expected)
        self.assertEqual(coalesce_cidrs(sorted(inputs)), expected)

    def test_result_is_idempotent(self) -> None:
        once = coalesce_cidrs(["10.0.0.0/24", "10.0.1.0/24", "10.0.4.0/24"])
        self.assertEqual(coalesce_cidrs(once), once)

    def test_accepts_network_objects_and_generators(self) -> None:
        values = (
            ipaddress.ip_network(cidr) for cidr in ["10.0.0.0/24", "10.0.1.0/24"]
        )
        self.assertEqual(
            coalesce_networks(values), [ipaddress.IPv4Network("10.0.0.0/23")]
        )

    def test_non_strict_masks_host_bits_before_merging(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.5/24", "10.0.1.9/24"], strict=False),
            ["10.0.0.0/23"],
        )

    def test_strict_rejects_host_bits(self) -> None:
        with self.assertRaises(CidrCoalesceError):
            coalesce_cidrs(["10.0.0.0/24", "10.0.1.9/24"])

    def test_invalid_entry_rejected(self) -> None:
        with self.assertRaises(CidrCoalesceError):
            coalesce_cidrs(["10.0.0.0/24", "garbage"])

    def test_invalid_entry_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            coalesce_cidrs(["10.0.0.0/24", None])  # type: ignore[list-item]

    def test_single_string_instead_of_iterable_rejected(self) -> None:
        for bad in ["10.0.0.0/24", b"10.0.0.0/24"]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    coalesce_cidrs(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

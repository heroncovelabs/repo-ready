import ipaddress
import itertools
import unittest

from repo_ready.cidr_prefix_coalescer_a23p1_d23m2_043 import (
    coalesce_cidrs,
    coalesce_networks,
    parse_network,
)


class TestParseNetwork(unittest.TestCase):
    def test_parses_ipv4_and_ipv6(self) -> None:
        self.assertEqual(parse_network("10.0.0.0/8"), ipaddress.IPv4Network("10.0.0.0/8"))
        self.assertEqual(parse_network("2001:db8::/32"), ipaddress.IPv6Network("2001:db8::/32"))

    def test_strips_whitespace(self) -> None:
        self.assertEqual(parse_network("  192.0.2.0/24\n"), ipaddress.IPv4Network("192.0.2.0/24"))

    def test_bare_address_is_host_prefix(self) -> None:
        self.assertEqual(parse_network("192.0.2.7").prefixlen, 32)
        self.assertEqual(parse_network("2001:db8::1").prefixlen, 128)

    def test_network_object_passes_through(self) -> None:
        network = ipaddress.IPv6Network("2001:db8::/64")
        self.assertIs(parse_network(network), network)

    def test_strict_rejects_host_bits(self) -> None:
        with self.assertRaisesRegex(ValueError, "host bits set"):
            parse_network("10.0.0.1/24")

    def test_non_strict_masks_host_bits(self) -> None:
        self.assertEqual(parse_network("10.0.0.1/24", strict=False), ipaddress.IPv4Network("10.0.0.0/24"))

    def test_rejects_malformed_strings(self) -> None:
        for value in ("10.0.0.0/33", "2001:db8::/129", "300.0.0.0/8", "not-a-net", "10.0.0.0/", "010.0.0.0/8"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "invalid CIDR network"):
                    parse_network(value)

    def test_rejects_empty_string(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    parse_network(value)

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 167772160, b"10.0.0.0/8", ("10.0.0.0", 8), ipaddress.IPv4Address("10.0.0.1")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_network(value)  # type: ignore[arg-type]


class TestCoalesceNetworks(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(coalesce_networks([]), [])
        self.assertEqual(coalesce_cidrs(iter(())), [])

    def test_single_network_unchanged(self) -> None:
        self.assertEqual(coalesce_cidrs(["198.51.100.0/24"]), ["198.51.100.0/24"])

    def test_merges_adjacent_siblings(self) -> None:
        self.assertEqual(coalesce_cidrs(["10.0.0.0/25", "10.0.0.128/25"]), ["10.0.0.0/24"])

    def test_merges_repeatedly_up_the_tree(self) -> None:
        quarters = ["10.0.0.0/26", "10.0.0.64/26", "10.0.0.128/26", "10.0.0.192/26"]
        self.assertEqual(coalesce_cidrs(quarters), ["10.0.0.0/24"])

    def test_adjacent_non_siblings_stay_separate(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.1.0/24", "10.0.2.0/24"]),
            ["10.0.1.0/24", "10.0.2.0/24"],
        )

    def test_adjacent_ranges_split_into_minimal_prefixes(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.1.0/24", "10.0.2.0/23", "10.0.4.0/24"]),
            ["10.0.1.0/24", "10.0.2.0/23", "10.0.4.0/24"],
        )
        self.assertEqual(
            coalesce_cidrs(["10.0.0.0/24", "10.0.1.0/24", "10.0.2.0/24"]),
            ["10.0.0.0/23", "10.0.2.0/24"],
        )

    def test_drops_contained_networks(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.0/8", "10.1.2.0/24", "10.255.255.255/32"]),
            ["10.0.0.0/8"],
        )

    def test_overlapping_and_duplicate_networks(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["192.0.2.0/24", "192.0.2.0/24", "192.0.2.128/25", "192.0.3.0/24"]),
            ["192.0.2.0/23"],
        )

    def test_disjoint_networks_sorted(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["203.0.113.0/24", "10.0.0.0/8", "172.16.0.0/12"]),
            ["10.0.0.0/8", "172.16.0.0/12", "203.0.113.0/24"],
        )

    def test_ipv6_merging_and_canonical_form(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["2001:0DB8:0000:0000::/49", "2001:db8:0:8000::/49", "2001:db8::1/128"]),
            ["2001:db8::/48"],
        )

    def test_mixed_families_ipv4_first(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["2001:db8::/33", "10.0.0.128/25", "2001:db8:8000::/33", "10.0.0.0/25"]),
            ["10.0.0.0/24", "2001:db8::/32"],
        )

    def test_ipv4_mapped_ipv6_not_merged_with_ipv4(self) -> None:
        self.assertEqual(
            coalesce_networks(["::ffff:10.0.0.0/120", "10.0.0.0/24"]),
            [ipaddress.IPv4Network("10.0.0.0/24"), ipaddress.IPv6Network("::ffff:a00:0/120")],
        )

    def test_full_address_spaces(self) -> None:
        self.assertEqual(coalesce_cidrs(["0.0.0.0/1", "128.0.0.0/1"]), ["0.0.0.0/0"])
        self.assertEqual(coalesce_cidrs(["::/0", "2001:db8::/32"]), ["::/0"])

    def test_host_prefixes_merge(self) -> None:
        self.assertEqual(coalesce_cidrs(["192.0.2.0", "192.0.2.1"]), ["192.0.2.0/31"])
        self.assertEqual(coalesce_cidrs(["::", "::1"]), ["::/127"])

    def test_accepts_network_objects(self) -> None:
        result = coalesce_networks([ipaddress.IPv4Network("10.0.0.0/25"), "10.0.0.128/25"])
        self.assertEqual(result, [ipaddress.IPv4Network("10.0.0.0/24")])

    def test_accepts_generators(self) -> None:
        self.assertEqual(coalesce_cidrs(f"10.0.{i}.0/24" for i in range(4)), ["10.0.0.0/22"])

    def test_order_independent(self) -> None:
        inputs = ["10.0.0.128/25", "2001:db8::/33", "10.0.0.0/25", "2001:db8:8000::/33", "192.0.2.0/24"]
        expected = ["10.0.0.0/24", "192.0.2.0/24", "2001:db8::/32"]
        for permutation in itertools.permutations(inputs):
            with self.subTest(permutation=permutation):
                self.assertEqual(coalesce_cidrs(permutation), expected)

    def test_does_not_mutate_input(self) -> None:
        inputs = ["10.0.0.128/25", "10.0.0.0/25"]
        coalesce_cidrs(inputs)
        self.assertEqual(inputs, ["10.0.0.128/25", "10.0.0.0/25"])

    def test_strict_mode_error_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^networks\[1\]: invalid CIDR network '10\.0\.0\.1/24'"):
            coalesce_cidrs(["10.0.0.0/24", "10.0.0.1/24"])

    def test_non_strict_mode_masks_host_bits(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.1/25", "10.0.0.200/25"], strict=False),
            ["10.0.0.0/24"],
        )

    def test_invalid_entry_type_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"^networks\[2\]: network must be a str"):
            coalesce_cidrs(["10.0.0.0/24", "::/0", 42])  # type: ignore[list-item]

    def test_rejects_bare_string_and_non_iterables(self) -> None:
        for value in ("10.0.0.0/24", b"10.0.0.0/24", None, 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    coalesce_networks(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

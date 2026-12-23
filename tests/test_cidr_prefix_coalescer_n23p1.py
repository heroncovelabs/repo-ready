import ipaddress
import unittest

from repo_ready.cidr_prefix_coalescer_n23p1 import (
    CidrCoalesceError,
    CoalescedPrefixes,
    coalesce,
    coalesce_strings,
    parse_network,
)


class TestParseNetwork(unittest.TestCase):
    def test_parses_ipv4_and_ipv6(self) -> None:
        self.assertEqual(parse_network("10.0.0.0/8"), ipaddress.IPv4Network("10.0.0.0/8"))
        self.assertEqual(parse_network("2001:db8::/32"), ipaddress.IPv6Network("2001:db8::/32"))

    def test_strips_whitespace(self) -> None:
        self.assertEqual(parse_network("  192.168.0.0/16\n"), ipaddress.IPv4Network("192.168.0.0/16"))

    def test_bare_address_is_host_prefix(self) -> None:
        self.assertEqual(parse_network("192.0.2.7"), ipaddress.IPv4Network("192.0.2.7/32"))
        self.assertEqual(parse_network("::1"), ipaddress.IPv6Network("::1/128"))

    def test_network_objects_pass_through(self) -> None:
        net = ipaddress.IPv6Network("fd00::/8")
        self.assertIs(parse_network(net), net)

    def test_host_bits_rejected_when_strict(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, "10.0.0.1/24"):
            parse_network("10.0.0.1/24")

    def test_host_bits_masked_when_not_strict(self) -> None:
        self.assertEqual(
            parse_network("10.0.0.1/24", strict=False), ipaddress.IPv4Network("10.0.0.0/24")
        )

    def test_invalid_strings_rejected(self) -> None:
        for bad in ["", "   ", "not-an-ip", "10.0.0.0/33", "256.0.0.0/8", "2001:db8::/129", "10.0.0.0/-1", "10.0.0.0/"]:
            with self.subTest(bad=bad), self.assertRaises(CidrCoalesceError):
                parse_network(bad)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_network("bogus")

    def test_non_string_types_rejected(self) -> None:
        for bad in [None, 42, 3.5, b"10.0.0.0/8", ipaddress.IPv4Address("10.0.0.1"), True]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_network(bad)  # type: ignore[arg-type]


class TestCoalesce(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = coalesce([])
        self.assertEqual(result, CoalescedPrefixes(ipv4=(), ipv6=()))
        self.assertEqual(result.as_strings(), [])

    def test_single_network_unchanged(self) -> None:
        self.assertEqual(coalesce_strings(["198.51.100.0/24"]), ["198.51.100.0/24"])

    def test_adjacent_ipv4_merge(self) -> None:
        self.assertEqual(coalesce_strings(["10.0.0.0/25", "10.0.0.128/25"]), ["10.0.0.0/24"])

    def test_adjacent_merge_cascades(self) -> None:
        nets = ["10.0.0.0/26", "10.0.0.64/26", "10.0.0.128/26", "10.0.0.192/26"]
        self.assertEqual(coalesce_strings(nets), ["10.0.0.0/24"])

    def test_overlapping_and_contained_networks(self) -> None:
        nets = ["10.0.0.0/8", "10.1.0.0/16", "10.255.255.255/32"]
        self.assertEqual(coalesce_strings(nets), ["10.0.0.0/8"])

    def test_duplicates_removed(self) -> None:
        self.assertEqual(
            coalesce_strings(["192.0.2.0/24", "192.0.2.0/24", "192.0.2.0/24"]), ["192.0.2.0/24"]
        )

    def test_adjacent_but_unaligned_not_merged_into_wider_prefix(self) -> None:
        # 10.0.1.0/24 + 10.0.2.0/24 are adjacent but do not form a valid /23.
        self.assertEqual(
            coalesce_strings(["10.0.2.0/24", "10.0.1.0/24"]), ["10.0.1.0/24", "10.0.2.0/24"]
        )

    def test_partial_merge_yields_minimal_set(self) -> None:
        nets = ["10.0.0.0/24", "10.0.1.0/24", "10.0.2.0/24"]
        self.assertEqual(coalesce_strings(nets), ["10.0.0.0/23", "10.0.2.0/24"])

    def test_non_adjacent_kept_and_sorted(self) -> None:
        nets = ["203.0.113.0/24", "8.8.8.0/24", "192.0.2.0/24"]
        self.assertEqual(coalesce_strings(nets), ["8.8.8.0/24", "192.0.2.0/24", "203.0.113.0/24"])

    def test_sorting_is_numeric_not_lexical(self) -> None:
        self.assertEqual(
            coalesce_strings(["10.0.0.0/24", "9.0.0.0/24", "100.0.0.0/24"]),
            ["9.0.0.0/24", "10.0.0.0/24", "100.0.0.0/24"],
        )

    def test_ipv6_merge(self) -> None:
        nets = ["2001:db8::/33", "2001:db8:8000::/33", "2001:db8:1::/48"]
        self.assertEqual(coalesce_strings(nets), ["2001:db8::/32"])

    def test_ipv6_canonical_compressed_output(self) -> None:
        self.assertEqual(
            coalesce_strings(["2001:0DB8:0000:0000:0000:0000:0000:0000/64"]), ["2001:db8::/64"]
        )

    def test_mixed_families_ipv4_first(self) -> None:
        nets = ["2001:db8::/48", "10.0.0.128/25", "2001:db8:1::/48", "10.0.0.0/25", "::/128"]
        result = coalesce(nets)
        self.assertEqual(result.ipv4, (ipaddress.IPv4Network("10.0.0.0/24"),))
        self.assertEqual(
            result.ipv6,
            (ipaddress.IPv6Network("::/128"), ipaddress.IPv6Network("2001:db8::/47")),
        )
        self.assertEqual(result.as_strings(), ["10.0.0.0/24", "::/128", "2001:db8::/47"])

    def test_families_never_merged_together(self) -> None:
        self.assertEqual(coalesce_strings(["0.0.0.0/0", "::/0"]), ["0.0.0.0/0", "::/0"])

    def test_full_address_space(self) -> None:
        self.assertEqual(coalesce_strings(["0.0.0.0/1", "128.0.0.0/1"]), ["0.0.0.0/0"])
        self.assertEqual(coalesce_strings(["::/1", "8000::/1"]), ["::/0"])

    def test_host_routes_merge(self) -> None:
        self.assertEqual(coalesce_strings(["192.0.2.0", "192.0.2.1"]), ["192.0.2.0/31"])
        self.assertEqual(coalesce_strings(["::", "::1"]), ["::/127"])

    def test_output_independent_of_input_order(self) -> None:
        nets = ["10.0.3.0/24", "2001:db8::/33", "10.0.0.0/23", "2001:db8:8000::/33", "10.0.2.0/24"]
        expected = ["10.0.0.0/22", "2001:db8::/32"]
        self.assertEqual(coalesce_strings(nets), expected)
        self.assertEqual(coalesce_strings(list(reversed(nets))), expected)
        self.assertEqual(coalesce_strings(sorted(nets)), expected)

    def test_accepts_generators_and_network_objects(self) -> None:
        nets = (ipaddress.ip_network(s) for s in ["10.0.0.0/25", "10.0.0.128/25"])
        self.assertEqual(coalesce_strings(nets), ["10.0.0.0/24"])

    def test_non_strict_masks_host_bits(self) -> None:
        self.assertEqual(
            coalesce_strings(["10.0.0.5/25", "10.0.0.200/25"], strict=False), ["10.0.0.0/24"]
        )

    def test_result_is_immutable(self) -> None:
        result = coalesce(["10.0.0.0/8"])
        with self.assertRaises(AttributeError):
            result.ipv4 = ()  # type: ignore[misc]


class TestCoalesceErrors(unittest.TestCase):
    def test_invalid_item_reports_index(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, r"item 1: invalid CIDR network 'nope'"):
            coalesce(["10.0.0.0/8", "nope"])

    def test_empty_item_reports_index(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, r"item 0: empty CIDR value"):
            coalesce([""])

    def test_host_bits_rejected_by_default(self) -> None:
        with self.assertRaisesRegex(CidrCoalesceError, r"item 0"):
            coalesce(["10.0.0.1/24"])

    def test_wrong_item_type_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"item 2: .*int"):
            coalesce(["10.0.0.0/8", "::/0", 7])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            coalesce("10.0.0.0/8")
        with self.assertRaises(TypeError):
            coalesce_strings(b"10.0.0.0/8")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

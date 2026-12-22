import ipaddress
import unittest

from repo_ready.cidr_prefix_coalescer import (
    CidrCoalesceError,
    coalesce_cidrs,
    coalesce_networks,
    parse_cidr,
)


class TestCoalesce(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(coalesce_cidrs([]), [])

    def test_adjacent_v4(self) -> None:
        self.assertEqual(coalesce_cidrs(["10.0.1.0/24", "10.0.0.0/24"]), ["10.0.0.0/23"])

    def test_overlap_and_duplicates(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.0.0/8", "10.1.0.0/16", "10.0.0.0/8"]), ["10.0.0.0/8"]
        )

    def test_non_adjacent_kept_sorted(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["192.168.0.0/24", "10.0.0.0/24"]),
            ["10.0.0.0/24", "192.168.0.0/24"],
        )

    def test_cascade_merge(self) -> None:
        nets = [f"10.0.{i}.0/24" for i in range(4)]
        self.assertEqual(coalesce_cidrs(nets), ["10.0.0.0/22"])

    def test_adjacent_but_unaligned_not_merged(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["10.0.1.0/24", "10.0.2.0/24"]), ["10.0.1.0/24", "10.0.2.0/24"]
        )

    def test_v6(self) -> None:
        self.assertEqual(coalesce_cidrs(["2001:db8::/33", "2001:db8:8000::/33"]), ["2001:db8::/32"])

    def test_mixed_versions_v4_first(self) -> None:
        self.assertEqual(
            coalesce_cidrs(["::/0", "0.0.0.0/1", "128.0.0.0/1"]), ["0.0.0.0/0", "::/0"]
        )

    def test_host_routes(self) -> None:
        self.assertEqual(coalesce_cidrs(["1.1.1.0/32", "1.1.1.1/32"]), ["1.1.1.0/31"])

    def test_accepts_network_objects_and_whitespace(self) -> None:
        got = coalesce_networks([ipaddress.ip_network("10.0.0.0/25"), " 10.0.0.128/25 "])
        self.assertEqual(got, [ipaddress.ip_network("10.0.0.0/24")])

    def test_deterministic_order_independent(self) -> None:
        a = ["10.0.0.0/24", "2001:db8::/64", "10.0.1.0/24"]
        self.assertEqual(coalesce_cidrs(a), coalesce_cidrs(list(reversed(a))))

    def test_generator_input(self) -> None:
        self.assertEqual(coalesce_cidrs(x for x in ["10.0.0.0/24"]), ["10.0.0.0/24"])


class TestErrors(unittest.TestCase):
    def test_bad_values(self) -> None:
        for bad in ["", "  ", "10.0.0.0", "10.0.0.1/24", "10.0.0.0/33", "garbage/8", "::1/129"]:
            with self.subTest(bad=bad), self.assertRaises(CidrCoalesceError):
                coalesce_cidrs([bad])

    def test_non_string(self) -> None:
        for bad in [None, 5, b"10.0.0.0/8", ipaddress.ip_address("10.0.0.1")]:
            with self.subTest(bad=bad), self.assertRaises(CidrCoalesceError):
                coalesce_cidrs([bad])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(CidrCoalesceError):
            coalesce_cidrs("10.0.0.0/8")

    def test_parse_cidr(self) -> None:
        self.assertEqual(str(parse_cidr("10.0.0.0/8")), "10.0.0.0/8")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CidrCoalesceError, ValueError))


if __name__ == "__main__":
    unittest.main()

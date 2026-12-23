import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.resolv_conf_option_parser_n23p1 import (
    FLAG_OPTIONS,
    ResolvConfIssue,
    parse_resolv_conf,
    parse_resolv_conf_file,
)


def issues(text: str) -> list[tuple[int, str, str]]:
    return [(i.line, i.code, i.token) for i in parse_resolv_conf(text).issues]


class TestLayout(unittest.TestCase):
    def test_typical_file(self) -> None:
        text = (
            "# generated\n; also a comment\n\n"
            "nameserver 192.0.2.1\nnameserver 2001:db8::1\n"
            "search example.com corp.example.com\noptions ndots:2 rotate\n"
        )
        self.assertEqual(
            parse_resolv_conf(text).to_dict(),
            {
                "nameservers": ["192.0.2.1", "2001:db8::1"],
                "search": ["example.com", "corp.example.com"],
                "options": {"ndots": 2, "rotate": True},
                "issues": [],
            },
        )

    def test_empty_text(self) -> None:
        self.assertEqual(
            parse_resolv_conf("").to_dict(), {"nameservers": [], "search": [], "options": {}, "issues": []}
        )

    def test_whitespace_crlf_bom_and_trailing_comments(self) -> None:
        result = parse_resolv_conf("\ufeff  nameserver\t192.0.2.1  # primary\r\nsearch a.test ;b.test\r\n")
        self.assertEqual(result.nameservers, ("192.0.2.1",))
        self.assertEqual(result.search, ("a.test",))
        self.assertEqual(result.issues, ())

    def test_unknown_and_wrong_case_directives(self) -> None:
        self.assertEqual(
            issues("sortlist 192.0.2.0\nNameserver 192.0.2.1\n"),
            [(1, "unknown_directive", "sortlist"), (2, "unknown_directive", "Nameserver")],
        )

    def test_missing_values(self) -> None:
        text = "nameserver\ndomain\nsearch # none\noptions\n"
        self.assertEqual(
            issues(text),
            [
                (1, "missing_value", "nameserver"),
                (2, "missing_value", "domain"),
                (3, "missing_value", "search"),
                (4, "missing_value", "options"),
            ],
        )

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_resolv_conf(b"nameserver 192.0.2.1\n")  # type: ignore[arg-type]


class TestNameservers(unittest.TestCase):
    def test_canonical_form_and_zone(self) -> None:
        result = parse_resolv_conf("nameserver 2001:0DB8:0:0::0001\nnameserver fe80::1%eth0\n")
        self.assertEqual(result.nameservers, ("2001:db8::1", "fe80::1%eth0"))

    def test_invalid_addresses_are_skipped(self) -> None:
        text = "nameserver dns.example.com\nnameserver 192.0.2.256\nnameserver 192.0.2.0/24\n"
        self.assertEqual(parse_resolv_conf(text).nameservers, ())
        self.assertEqual(
            [code for _, code, _ in issues(text)], ["invalid_nameserver"] * 3
        )

    def test_extra_values(self) -> None:
        text = "nameserver 192.0.2.1 192.0.2.2\n"
        self.assertEqual(parse_resolv_conf(text).nameservers, ("192.0.2.1",))
        self.assertEqual(issues(text), [(1, "extra_value", "192.0.2.2")])

    def test_more_than_three_are_kept_and_reported(self) -> None:
        text = "".join(f"nameserver 192.0.2.{n}\n" for n in range(1, 5))
        self.assertEqual(len(parse_resolv_conf(text).nameservers), 4)
        self.assertEqual(issues(text), [(4, "excess_nameserver", "192.0.2.4")])


class TestSearch(unittest.TestCase):
    def test_last_search_or_domain_wins(self) -> None:
        self.assertEqual(parse_resolv_conf("search a b\ndomain c\n").search, ("c",))
        self.assertEqual(parse_resolv_conf("domain c\nsearch a b\n").search, ("a", "b"))

    def test_empty_line_does_not_clear_search(self) -> None:
        self.assertEqual(parse_resolv_conf("search a\nsearch\n").search, ("a",))

    def test_domain_extra_value(self) -> None:
        self.assertEqual(issues("domain a b\n"), [(1, "extra_value", "b")])


class TestOptions(unittest.TestCase):
    def test_every_flag_is_true(self) -> None:
        result = parse_resolv_conf("options " + " ".join(sorted(FLAG_OPTIONS)))
        self.assertEqual(dict(result.options), {name: True for name in FLAG_OPTIONS})
        self.assertEqual(result.issues, ())

    def test_integers_accumulate_sorted_and_last_wins(self) -> None:
        result = parse_resolv_conf("options timeout:3 ndots:1\noptions attempts:4 ndots:007\n")
        self.assertEqual(list(result.options.items()), [("attempts", 4), ("ndots", 7), ("timeout", 3)])

    def test_zero_and_exact_caps(self) -> None:
        result = parse_resolv_conf("options ndots:0 timeout:30 attempts:5\n")
        self.assertEqual(dict(result.options), {"attempts": 5, "ndots": 0, "timeout": 30})
        self.assertEqual(result.issues, ())

    def test_values_above_cap_are_capped(self) -> None:
        huge = "attempts:" + "9" * 5000
        result = parse_resolv_conf(f"options ndots:16 timeout:31 {huge}\n")
        self.assertEqual(dict(result.options), {"attempts": 5, "ndots": 15, "timeout": 30})
        self.assertEqual([i.code for i in result.issues], ["capped_option_value"] * 3)

    def test_invalid_values_keep_earlier_setting(self) -> None:
        bad = ["ndots", "ndots:", "ndots:-1", "ndots:+2", "ndots:1.5", "ndots:2x", "ndots:\u0662", "rotate:1"]
        for token in bad:
            with self.subTest(token=token):
                result = parse_resolv_conf(f"options ndots:2\noptions {token}\n")
                self.assertEqual(dict(result.options), {"ndots": 2})
                self.assertEqual(result.issues, (ResolvConfIssue(2, "invalid_option_value", token),))

    def test_unknown_option(self) -> None:
        self.assertEqual(issues("options bogus:1\n"), [(1, "unknown_option", "bogus:1")])

    def test_options_are_read_only(self) -> None:
        with self.assertRaises(TypeError):
            parse_resolv_conf("options rotate").options["debug"] = True  # type: ignore[index]


class TestDeterminism(unittest.TestCase):
    def test_option_order_does_not_change_output(self) -> None:
        first = parse_resolv_conf("options rotate ndots:2 edns0\n")
        second = parse_resolv_conf("options edns0 rotate ndots:2\n")
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first.to_dict()), json.dumps(second.to_dict()))


class TestParseFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "resolv.conf"

    def test_reads_str_or_path_and_tolerates_bad_utf8(self) -> None:
        self.path.write_bytes(b"# \xff\nnameserver 192.0.2.1\n")
        self.assertEqual(parse_resolv_conf_file(self.path).nameservers, ("192.0.2.1",))
        self.assertEqual(parse_resolv_conf_file(str(self.path)), parse_resolv_conf_file(self.path))

    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            parse_resolv_conf_file(self.path)


if __name__ == "__main__":
    unittest.main()

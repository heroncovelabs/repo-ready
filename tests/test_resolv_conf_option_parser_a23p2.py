import os
import tempfile
import unittest

from repo_ready.resolv_conf_option_parser_a23p2 import (
    ResolvConfError,
    parse_resolv_conf,
    parse_resolv_conf_file,
)


class TestParse(unittest.TestCase):
    def test_basic(self) -> None:
        conf = parse_resolv_conf(
            "# c\n; c\nnameserver 8.8.8.8\nnameserver ::1\nnameserver 8.8.8.8\n"
            "search Example.com corp.local\n"
            "options ndots:2 rotate timeout:5 edns0\n"
        )
        self.assertEqual(conf.nameservers, ("8.8.8.8", "::1"))
        self.assertEqual(conf.search, ("example.com", "corp.local"))
        self.assertEqual(conf.option("ndots"), 2)
        self.assertEqual(conf.option("attempts"), None)
        self.assertEqual(conf.flags, ("edns0", "rotate"))
        self.assertEqual(
            conf.to_dict()["options"],
            {"flags": ["edns0", "rotate"], "values": {"ndots": 2, "timeout": 5}},
        )

    def test_empty(self) -> None:
        conf = parse_resolv_conf("")
        self.assertEqual(conf.nameservers, ())
        self.assertEqual(conf.search, ())

    def test_last_search_or_domain_wins(self) -> None:
        conf = parse_resolv_conf("search a.com\ndomain b.com\n")
        self.assertEqual(conf.search, ("b.com",))

    def test_sortlist_and_zone(self) -> None:
        conf = parse_resolv_conf(
            "sortlist 10.0.0.0/255.0.0.0 192.168.0.0/16 1.2.3.4\n"
            "nameserver fe80::1%eth0\n"
        )
        self.assertEqual(
            conf.sortlist, ("10.0.0.0/255.0.0.0", "192.168.0.0/16", "1.2.3.4")
        )
        self.assertEqual(conf.nameservers, ("fe80::1%eth0",))

    def test_deterministic_option_order(self) -> None:
        a = parse_resolv_conf("options timeout:1 ndots:1 rotate debug")
        b = parse_resolv_conf("options debug rotate\noptions ndots:1 timeout:1")
        self.assertEqual(a, b)

    def test_case_insensitive_directive_and_crlf(self) -> None:
        conf = parse_resolv_conf("NAMESERVER 1.1.1.1\r\n")
        self.assertEqual(conf.nameservers, ("1.1.1.1",))

    def test_later_option_overrides(self) -> None:
        conf = parse_resolv_conf("options ndots:1\noptions ndots:3")
        self.assertEqual(conf.option("ndots"), 3)


class TestErrors(unittest.TestCase):
    def assert_bad(self, text: str) -> None:
        with self.assertRaises(ResolvConfError):
            parse_resolv_conf(text)

    def test_bad_inputs(self) -> None:
        for text in [
            "nameserver",
            "nameserver 1.1.1.1 2.2.2.2",
            "nameserver example.com",
            "nameserver 1.2.3.4%eth0",
            "nameserver fe80::1%",
            "nameserver 999.1.1.1",
            "bogus 1",
            "search",
            "domain a.com b.com",
            "search -bad.com",
            "search a..com",
            "search a b c d e f g",
            "sortlist",
            "sortlist nope",
            "sortlist 1.2.3.4/",
            "sortlist 1.2.3.4/99",
            "options",
            "options unknown",
            "options ndots",
            "options ndots:",
            "options ndots:x",
            "options ndots:-1",
            "options ndots:16",
            "options timeout:31",
            "options attempts:6",
            "options rotate:1",
        ]:
            with self.subTest(text=text):
                self.assert_bad(text)

    def test_long_search(self) -> None:
        label = "a" * 60
        self.assert_bad("search " + " ".join(f"{label}{i}.com" for i in range(5)))

    def test_non_str(self) -> None:
        with self.assertRaises(ResolvConfError):
            parse_resolv_conf(b"nameserver 1.1.1.1")  # type: ignore[arg-type]

    def test_error_has_line_number(self) -> None:
        with self.assertRaisesRegex(ResolvConfError, "line 2"):
            parse_resolv_conf("nameserver 1.1.1.1\nfoo\n")


class TestFile(unittest.TestCase):
    def test_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "resolv.conf")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("nameserver 9.9.9.9\n")
            self.assertEqual(parse_resolv_conf_file(p).nameservers, ("9.9.9.9",))
            with self.assertRaises(ResolvConfError):
                parse_resolv_conf_file(os.path.join(d, "missing"))


if __name__ == "__main__":
    unittest.main()

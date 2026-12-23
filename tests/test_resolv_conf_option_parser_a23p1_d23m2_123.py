import tempfile
import unittest
from pathlib import Path

from repo_ready.resolv_conf_option_parser_a23p1_d23m2_123 import (
    ResolvConfError,
    parse_resolv_conf,
    parse_resolv_conf_file,
)


class TestParse(unittest.TestCase):
    def test_full(self) -> None:
        r = parse_resolv_conf(
            "# c\nnameserver 8.8.8.8\nnameserver ::1 ; x\n"
            "search Example.com corp.local.\ndomain Foo.org\n"
            "sortlist 10.0.0.0/255.0.0.0 1.2.3.4\n"
            "options timeout:2 ndots:3 rotate edns0 rotate\n"
        )
        self.assertEqual(r.nameservers, ("8.8.8.8", "::1"))
        self.assertEqual(r.search, ("example.com", "corp.local."))
        self.assertEqual(r.domain, "foo.org")
        self.assertEqual(r.sortlist, ("10.0.0.0/255.0.0.0", "1.2.3.4"))
        self.assertEqual(r.int_options, (("ndots", 3), ("timeout", 2)))
        self.assertEqual(r.option("ndots"), 3)
        self.assertIsNone(r.option("attempts"))
        self.assertEqual(r.flags, ("edns0", "rotate"))

    def test_empty(self) -> None:
        r = parse_resolv_conf("\n  \n# only\n")
        self.assertEqual(r.nameservers, ())
        self.assertIsNone(r.domain)

    def test_last_search_wins(self) -> None:
        r = parse_resolv_conf("search a.com\nsearch b.com\n")
        self.assertEqual(r.search, ("b.com",))

    def test_deterministic(self) -> None:
        t = "options rotate edns0 ndots:1\nnameserver 1.1.1.1\n"
        self.assertEqual(parse_resolv_conf(t), parse_resolv_conf(t))

    def test_errors(self) -> None:
        bad = [
            "bogus 1",
            "nameserver",
            "nameserver 1.2.3",
            "nameserver 1.1.1.1 2.2.2.2",
            "search",
            "search a.com -bad.com",
            "search a..com",
            "search " + " ".join(f"d{i}.com" for i in range(7)),
            "domain",
            "domain a b",
            "sortlist",
            "sortlist 1.2.3.4/zz",
            "sortlist ::1",
            "options",
            "options ndots",
            "options ndots:",
            "options ndots:-1",
            "options ndots:x",
            "options unknown",
            "options rotate:1",
            "options Rotate",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(ResolvConfError):
                    parse_resolv_conf(text)

    def test_error_has_line_number(self) -> None:
        with self.assertRaisesRegex(ResolvConfError, "line 2"):
            parse_resolv_conf("nameserver 1.1.1.1\nfoo\n")

    def test_non_str(self) -> None:
        with self.assertRaises(ResolvConfError):
            parse_resolv_conf(b"nameserver 1.1.1.1")  # type: ignore[arg-type]

    def test_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "resolv.conf"
            p.write_text("nameserver 9.9.9.9\n", encoding="utf-8")
            self.assertEqual(parse_resolv_conf_file(p).nameservers, ("9.9.9.9",))
            with self.assertRaises(ResolvConfError):
                parse_resolv_conf_file(Path(d) / "missing")


if __name__ == "__main__":
    unittest.main()

import dataclasses
import unittest

from repo_ready.resolv_conf_option_parser_c23p1 import (
    ResolvConf,
    ResolvOptions,
    parse_resolv_conf,
)


class TestDefaults(unittest.TestCase):
    def test_empty_input_yields_defaults(self) -> None:
        for text in ("", "   \n\t\n", "# only a comment\n; another\n"):
            result = parse_resolv_conf(text)
            self.assertEqual(
                result,
                ResolvConf(
                    nameservers=(),
                    search=(),
                    options=ResolvOptions(),
                    unknown_directives=(),
                ),
            )

    def test_default_option_values(self) -> None:
        options = ResolvOptions()
        self.assertEqual((options.ndots, options.timeout, options.attempts), (1, 5, 2))
        self.assertFalse(options.rotate)
        self.assertEqual(options.unknown, ())

    def test_dataclasses_are_frozen(self) -> None:
        result = parse_resolv_conf("nameserver 1.1.1.1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.nameservers = ()  # type: ignore[misc]


class TestNameservers(unittest.TestCase):
    def test_ipv4_and_ipv6_in_file_order(self) -> None:
        text = "nameserver 10.0.0.2\nnameserver 2001:DB8::1\nnameserver 8.8.8.8\n"
        self.assertEqual(
            parse_resolv_conf(text).nameservers,
            ("10.0.0.2", "2001:db8::1", "8.8.8.8"),
        )

    def test_duplicate_nameservers_are_kept(self) -> None:
        text = "nameserver 1.1.1.1\nnameserver 1.1.1.1\n"
        self.assertEqual(parse_resolv_conf(text).nameservers, ("1.1.1.1", "1.1.1.1"))

    def test_tabs_and_inline_comment(self) -> None:
        result = parse_resolv_conf("nameserver\t127.0.0.1 # local\n")
        self.assertEqual(result.nameservers, ("127.0.0.1",))

    def test_invalid_address_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_resolv_conf("nameserver 1.1.1.1\nnameserver 999.1.1.1\n")

    def test_missing_or_extra_address_raises(self) -> None:
        for text in ("nameserver\n", "nameserver 1.1.1.1 8.8.8.8\n"):
            with self.assertRaisesRegex(ValueError, "exactly one address"):
                parse_resolv_conf(text)

    def test_hostname_is_not_an_address(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid nameserver address"):
            parse_resolv_conf("nameserver dns.example.com\n")


class TestSearchAndDomain(unittest.TestCase):
    def test_search_list_is_normalized(self) -> None:
        result = parse_resolv_conf("search Example.COM. corp.internal\n")
        self.assertEqual(result.search, ("example.com", "corp.internal"))

    def test_search_line_replaces_earlier_search(self) -> None:
        text = "search a.com\nsearch b.com c.com\n"
        self.assertEqual(parse_resolv_conf(text).search, ("b.com", "c.com"))

    def test_domain_sets_single_search_entry(self) -> None:
        self.assertEqual(
            parse_resolv_conf("domain Corp.Local\n").search, ("corp.local",)
        )

    def test_last_of_domain_and_search_wins(self) -> None:
        self.assertEqual(
            parse_resolv_conf("search a.com b.com\ndomain c.com\n").search,
            ("c.com",),
        )
        self.assertEqual(
            parse_resolv_conf("domain c.com\nsearch a.com b.com\n").search,
            ("a.com", "b.com"),
        )

    def test_empty_search_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one domain"):
            parse_resolv_conf("search\n")

    def test_domain_requires_exactly_one_name(self) -> None:
        for text in ("domain\n", "domain a.com b.com\n"):
            with self.assertRaisesRegex(ValueError, "exactly one domain"):
                parse_resolv_conf(text)

    def test_invalid_domain_names_raise(self) -> None:
        bad = [
            "a..b.com",
            "-a.com",
            "a-.com",
            "a_b.com",
            ".",
            "bad_label.com",
            "x" * 64 + ".com",
        ]
        for name in bad:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "invalid domain name"):
                    parse_resolv_conf(f"search {name}\n")

    def test_domain_length_boundary(self) -> None:
        exact = ".".join(["a" * 63] * 3 + ["b" * 61])
        self.assertEqual(len(exact), 253)
        self.assertEqual(parse_resolv_conf(f"search {exact}\n").search, (exact,))
        too_long = ".".join(["a" * 63] * 3 + ["b" * 62])
        with self.assertRaisesRegex(ValueError, "invalid domain name"):
            parse_resolv_conf(f"search {too_long}\n")


class TestOptions(unittest.TestCase):
    def test_typed_options_and_flags(self) -> None:
        result = parse_resolv_conf(
            "options ndots:3 timeout:10 attempts:4 rotate edns0 no-aaaa\n"
        )
        options = result.options
        self.assertEqual((options.ndots, options.timeout, options.attempts), (3, 10, 4))
        self.assertTrue(options.rotate)
        self.assertTrue(options.edns0)
        self.assertTrue(options.no_aaaa)
        self.assertFalse(options.use_vc)
        self.assertEqual(options.unknown, ())

    def test_every_flag_maps_to_its_field(self) -> None:
        words = (
            "edns0 inet6 no-aaaa no-check-names no-reload no-tld-query rotate "
            "single-request single-request-reopen trust-ad use-vc"
        )
        options = parse_resolv_conf(f"options {words}\n").options
        for field in (
            "edns0",
            "inet6",
            "no_aaaa",
            "no_check_names",
            "no_reload",
            "no_tld_query",
            "rotate",
            "single_request",
            "single_request_reopen",
            "trust_ad",
            "use_vc",
        ):
            with self.subTest(field=field):
                self.assertIs(getattr(options, field), True)

    def test_repeated_options_keep_last_value(self) -> None:
        options = parse_resolv_conf("options ndots:2\noptions ndots:4 timeout:7\n").options
        self.assertEqual((options.ndots, options.timeout), (4, 7))

    def test_unknown_options_are_kept_in_order(self) -> None:
        options = parse_resolv_conf("options zeta alpha:1 ndots:2 zeta\n").options
        self.assertEqual(options.unknown, ("zeta", "alpha:1", "zeta"))
        self.assertEqual(options.ndots, 2)

    def test_integer_boundaries(self) -> None:
        low = parse_resolv_conf("options ndots:0 timeout:1 attempts:1\n").options
        self.assertEqual((low.ndots, low.timeout, low.attempts), (0, 1, 1))
        high = parse_resolv_conf("options ndots:15 timeout:30 attempts:5\n").options
        self.assertEqual((high.ndots, high.timeout, high.attempts), (15, 30, 5))

    def test_integer_out_of_range_raises(self) -> None:
        for word in ("ndots:16", "timeout:0", "timeout:31", "attempts:0", "attempts:6"):
            with self.subTest(word=word):
                with self.assertRaisesRegex(ValueError, "outside"):
                    parse_resolv_conf(f"options {word}\n")

    def test_malformed_integer_values_raise(self) -> None:
        for word in ("ndots:", "ndots:-1", "ndots:+2", "timeout:1.5", "attempts:x"):
            with self.subTest(word=word):
                with self.assertRaisesRegex(ValueError, "not an integer|requires a value"):
                    parse_resolv_conf(f"options {word}\n")

    def test_integer_option_without_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a value"):
            parse_resolv_conf("options timeout\n")

    def test_flag_with_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "takes no value"):
            parse_resolv_conf("options rotate:1\n")

    def test_options_without_words_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one option"):
            parse_resolv_conf("options\n")


class TestUnknownDirectivesAndComments(unittest.TestCase):
    def test_unknown_directives_are_recorded_in_order(self) -> None:
        text = "sortlist 10.0.0.0/8\nmystery a b\nnameserver 1.1.1.1\nlookup file\n"
        result = parse_resolv_conf(text)
        self.assertEqual(result.unknown_directives, ("sortlist", "mystery", "lookup"))
        self.assertEqual(result.nameservers, ("1.1.1.1",))

    def test_comments_hide_content(self) -> None:
        text = (
            "# nameserver 9.9.9.9\n"
            "; search hidden.example\n"
            "nameserver 1.1.1.1 ; trailing\n"
            "search real.example # note\n"
        )
        result = parse_resolv_conf(text)
        self.assertEqual(result.nameservers, ("1.1.1.1",))
        self.assertEqual(result.search, ("real.example",))
        self.assertEqual(result.unknown_directives, ())

    def test_crlf_line_endings(self) -> None:
        result = parse_resolv_conf("nameserver 1.1.1.1\r\nsearch a.com\r\n")
        self.assertEqual(result.nameservers, ("1.1.1.1",))
        self.assertEqual(result.search, ("a.com",))

    def test_realistic_file(self) -> None:
        text = (
            "# Generated by DHCP\n"
            "search corp.example. lab.example\n"
            "nameserver 10.1.0.53\n"
            "nameserver fd00::53\n"
            "options ndots:2 timeout:3 edns0 trust-ad\n"
        )
        result = parse_resolv_conf(text)
        self.assertEqual(result.nameservers, ("10.1.0.53", "fd00::53"))
        self.assertEqual(result.search, ("corp.example", "lab.example"))
        self.assertEqual(result.options.ndots, 2)
        self.assertEqual(result.options.timeout, 3)
        self.assertTrue(result.options.edns0)
        self.assertTrue(result.options.trust_ad)
        self.assertFalse(result.options.rotate)


class TestInputTypes(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_resolv_conf(b"nameserver 1.1.1.1\n")  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        text = "nameserver 8.8.4.4\nsearch x.org\noptions rotate ndots:5\n"
        self.assertEqual(parse_resolv_conf(text), parse_resolv_conf(text))


if __name__ == "__main__":
    unittest.main()

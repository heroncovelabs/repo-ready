import dataclasses
import unittest

from repo_ready.http_cache_control_parser_n23p1 import (
    CacheControl,
    parse_cache_control,
)


class TestCacheControlDataclass(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        value = CacheControl()
        self.assertEqual(
            value,
            CacheControl(None, None, False, False, False, ()),
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            value.max_age = 1  # type: ignore[misc]


class TestParseHappyPaths(unittest.TestCase):
    def test_max_age(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=300").s_maxage, 300)

    def test_no_store(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_private_bare(self) -> None:
        result = parse_cache_control("private")
        self.assertTrue(result.private)
        self.assertEqual(result.private_fields, ())

    def test_public(self) -> None:
        self.assertTrue(parse_cache_control("public").public)

    def test_combined_directives(self) -> None:
        result = parse_cache_control("public, max-age=600, s-maxage=60")
        self.assertEqual(
            result,
            CacheControl(
                max_age=600, s_maxage=60, no_store=False, private=False, public=True
            ),
        )

    def test_unknown_directives_are_ignored(self) -> None:
        result = parse_cache_control("no-cache, must-revalidate, max-age=5")
        self.assertEqual(result, CacheControl(max_age=5))

    def test_directive_names_are_case_insensitive(self) -> None:
        result = parse_cache_control("Max-Age=10, NO-STORE, Public")
        self.assertEqual(result.max_age, 10)
        self.assertTrue(result.no_store)
        self.assertTrue(result.public)

    def test_whitespace_around_tokens_is_ignored(self) -> None:
        result = parse_cache_control("  max-age = 7 ,\tprivate  ")
        self.assertEqual((result.max_age, result.private), (7, True))

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_private_field_list(self) -> None:
        result = parse_cache_control('private="Set-Cookie, X-Token"')
        self.assertTrue(result.private)
        self.assertEqual(result.private_fields, ("set-cookie", "x-token"))

    def test_private_field_list_is_sorted_and_deduplicated(self) -> None:
        result = parse_cache_control('private="b, A", private="a"')
        self.assertEqual(result.private_fields, ("a", "b"))

    def test_quoted_comma_does_not_split_directives(self) -> None:
        result = parse_cache_control('no-cache="a, private", public')
        self.assertFalse(result.private)
        self.assertEqual(result.private_fields, ())
        self.assertTrue(result.public)


class TestParseEdgeCases(unittest.TestCase):
    def test_empty_and_blank_input_gives_defaults(self) -> None:
        for header in ("", "   ", "\t"):
            self.assertEqual(parse_cache_control(header), CacheControl())

    def test_empty_list_elements_are_skipped(self) -> None:
        self.assertEqual(parse_cache_control(",, public ,"), CacheControl(public=True))

    def test_zero_max_age_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_leading_zeros_are_decimal(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0010").max_age, 10)

    def test_large_delta_seconds(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=2147483648").max_age, 2147483648
        )

    def test_duplicate_equal_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)

    def test_duplicate_flags_are_accepted(self) -> None:
        result = parse_cache_control("no-store, no-store, public, public")
        self.assertEqual((result.no_store, result.public), (True, True))

    def test_escaped_quote_inside_private_list_is_not_a_valid_field_name(self) -> None:
        with self.assertRaises(ValueError):
            parse_cache_control(r'private="a\"b"')

    def test_escaped_quote_inside_other_directive_is_accepted(self) -> None:
        result = parse_cache_control(r'no-cache="a\"b", max-age=3')
        self.assertEqual(result.max_age, 3)

    def test_max_age_and_s_maxage_are_independent(self) -> None:
        result = parse_cache_control("max-age=1, s-maxage=2")
        self.assertEqual((result.max_age, result.s_maxage), (1, 2))

    def test_absent_directives_stay_none(self) -> None:
        result = parse_cache_control("public")
        self.assertIsNone(result.max_age)
        self.assertIsNone(result.s_maxage)

    def test_deterministic(self) -> None:
        header = 'private="b,a", max-age=3, no-store'
        self.assertEqual(parse_cache_control(header), parse_cache_control(header))


class TestParseErrors(unittest.TestCase):
    def assertRejects(self, header: str) -> None:
        with self.assertRaises(ValueError):
            parse_cache_control(header)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_cache_control(None)  # type: ignore[arg-type]

    def test_max_age_without_value(self) -> None:
        self.assertRejects("max-age")

    def test_max_age_with_empty_value(self) -> None:
        self.assertRejects("max-age=")
        self.assertRejects("max-age= ")

    def test_max_age_non_numeric(self) -> None:
        for header in ("max-age=abc", "max-age=1a", "max-age=x1"):
            self.assertRejects(header)

    def test_max_age_negative_or_signed(self) -> None:
        self.assertRejects("max-age=-1")
        self.assertRejects("max-age=+5")

    def test_max_age_fractional(self) -> None:
        self.assertRejects("max-age=1.5")

    def test_max_age_internal_space(self) -> None:
        self.assertRejects("max-age=1 2")

    def test_s_maxage_malformed(self) -> None:
        self.assertRejects("s-maxage")
        self.assertRejects("s-maxage=")
        self.assertRejects("s-maxage=-3")

    def test_conflicting_max_age(self) -> None:
        self.assertRejects("max-age=1, max-age=2")

    def test_conflicting_s_maxage(self) -> None:
        self.assertRejects("s-maxage=1, s-maxage=9")

    def test_quoted_delta_seconds_malformed(self) -> None:
        self.assertRejects('max-age="5')
        self.assertRejects('max-age="x"')
        self.assertRejects('max-age=5"')

    def test_flag_with_argument_is_rejected(self) -> None:
        self.assertRejects("no-store=1")
        self.assertRejects("public=yes")
        self.assertRejects("no-store=")

    def test_private_list_must_be_quoted(self) -> None:
        self.assertRejects("private=Set-Cookie")

    def test_private_list_empty_or_blank(self) -> None:
        self.assertRejects('private=""')
        self.assertRejects('private=" , "')

    def test_private_list_invalid_field_name(self) -> None:
        self.assertRejects('private="bad name"')
        self.assertRejects('private="a;b"')

    def test_unterminated_quote(self) -> None:
        self.assertRejects('private="abc')

    def test_unescaped_quote_inside_quoted_string(self) -> None:
        self.assertRejects('private="a"b"')

    def test_dangling_escape(self) -> None:
        self.assertRejects('private="a\\"')

    def test_invalid_directive_name(self) -> None:
        self.assertRejects("ma x=1")
        self.assertRejects("=5")
        self.assertRejects('"max-age"=5')

    def test_empty_directive_value_before_name_check(self) -> None:
        self.assertRejects("public=")

    def test_error_message_does_not_echo_header(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_cache_control("max-age=hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

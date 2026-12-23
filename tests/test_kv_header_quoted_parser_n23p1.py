import unittest

from repo_ready.kv_header_quoted_parser_n23p1 import (
    KeyValue,
    ParameterError,
    parse_kv_params,
)


class TestParseKvParams(unittest.TestCase):
    def test_single_token_pair(self) -> None:
        self.assertEqual(parse_kv_params("a=1"), (KeyValue("a", "1"),))

    def test_multiple_pairs_keep_order(self) -> None:
        self.assertEqual(
            parse_kv_params("charset=utf-8; boundary=abc"),
            (KeyValue("charset", "utf-8"), KeyValue("boundary", "abc")),
        )

    def test_duplicate_names_are_kept_in_order(self) -> None:
        self.assertEqual(
            parse_kv_params("a=1;a=2"),
            (KeyValue("a", "1"), KeyValue("a", "2")),
        )

    def test_empty_and_blank_input_yield_empty_tuple(self) -> None:
        for text in ("", "   ", "\t", ";", " ; ;  ;"):
            self.assertEqual(parse_kv_params(text), ())

    def test_empty_segments_are_skipped(self) -> None:
        self.assertEqual(
            parse_kv_params("a=1;;b=2;"),
            (KeyValue("a", "1"), KeyValue("b", "2")),
        )

    def test_whitespace_around_semicolons_is_ignored(self) -> None:
        self.assertEqual(
            parse_kv_params("  a=1 \t;\tb=2  "),
            (KeyValue("a", "1"), KeyValue("b", "2")),
        )

    def test_token_special_characters_in_name_and_value(self) -> None:
        self.assertEqual(
            parse_kv_params("x-my.name!#$=v&'*+^_`|~-1"),
            (KeyValue("x-my.name!#$", "v&'*+^_`|~-1"),),
        )

    def test_quoted_value_with_space_and_semicolon(self) -> None:
        self.assertEqual(
            parse_kv_params('a="x y; z"'),
            (KeyValue("a", "x y; z"),),
        )

    def test_empty_quoted_value(self) -> None:
        self.assertEqual(parse_kv_params('a=""'), (KeyValue("a", ""),))

    def test_escaped_quote_is_unescaped(self) -> None:
        self.assertEqual(parse_kv_params(r'a="x\"y"'), (KeyValue("a", 'x"y'),))

    def test_escaped_backslash_is_unescaped(self) -> None:
        self.assertEqual(parse_kv_params(r'a="x\\y"'), (KeyValue("a", "x\\y"),))

    def test_escaped_ordinary_character_is_unescaped(self) -> None:
        self.assertEqual(parse_kv_params(r'a="\a\b"'), (KeyValue("a", "ab"),))

    def test_escaped_space_and_tab_are_allowed(self) -> None:
        self.assertEqual(parse_kv_params('a="x\\ y\\\tz"'), (KeyValue("a", "x y\tz"),))

    def test_semicolon_after_quoted_value(self) -> None:
        self.assertEqual(
            parse_kv_params('a="1" ; b=2'),
            (KeyValue("a", "1"), KeyValue("b", "2")),
        )

    def test_non_ascii_obs_text_in_quoted_value(self) -> None:
        self.assertEqual(parse_kv_params('a="\u00e9t\u00e9"'), (KeyValue("a", "\u00e9t\u00e9"),))

    def test_quoted_value_is_deterministic(self) -> None:
        text = r'name="a\"b"; size=10'
        self.assertEqual(parse_kv_params(text), parse_kv_params(text))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_kv_params(b"a=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_kv_params(None)  # type: ignore[arg-type]


class TestParseKvParamsErrors(unittest.TestCase):
    def test_parameter_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ParameterError, ValueError))

    def test_unclosed_quoted_string_is_rejected(self) -> None:
        for text in ('a="x', 'a="', 'a="x y; b=2', r'a="x\"'):
            with self.assertRaisesRegex(ParameterError, "unclosed"):
                parse_kv_params(text)

    def test_dangling_escape_at_end_is_unclosed(self) -> None:
        with self.assertRaisesRegex(ParameterError, "unclosed"):
            parse_kv_params('a="x\\')

    def test_missing_name_is_rejected(self) -> None:
        for text in ("=1", "; =1", '="x"'):
            with self.assertRaisesRegex(ParameterError, "invalid parameter name"):
                parse_kv_params(text)

    def test_missing_equals_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "missing '='"):
            parse_kv_params("a")
        with self.assertRaisesRegex(ParameterError, "missing '='"):
            parse_kv_params("a; b=1")
        with self.assertRaisesRegex(ParameterError, "missing '='"):
            parse_kv_params("a = 1")

    def test_missing_value_is_rejected(self) -> None:
        for text in ("a=", "a=;b=1", "a= "):
            with self.assertRaisesRegex(ParameterError, "missing value"):
                parse_kv_params(text)

    def test_unquoted_value_with_non_token_character_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "unexpected character"):
            parse_kv_params("type=text/plain")
        with self.assertRaisesRegex(ParameterError, "unexpected character"):
            parse_kv_params("a=b c")

    def test_trailing_content_after_quoted_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "unexpected character"):
            parse_kv_params('a="b"c')

    def test_control_character_in_quoted_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "invalid character"):
            parse_kv_params('a="x\x01y"')

    def test_del_character_in_quoted_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "invalid character"):
            parse_kv_params('a="x\x7fy"')

    def test_invalid_escaped_character_is_rejected(self) -> None:
        with self.assertRaisesRegex(ParameterError, "invalid escaped character"):
            parse_kv_params('a="x\\\x01"')

    def test_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ParameterError) as ctx:
            parse_kv_params('token="hunter2')
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

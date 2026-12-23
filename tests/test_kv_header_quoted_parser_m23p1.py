import unittest

from repo_ready.kv_header_quoted_parser_m23p1 import parse_kv_params


class TestHappyPaths(unittest.TestCase):
    def test_single_token_parameter(self) -> None:
        self.assertEqual(parse_kv_params("charset=utf-8"), (("charset", "utf-8"),))

    def test_multiple_parameters_keep_order_and_duplicates(self) -> None:
        self.assertEqual(
            parse_kv_params("a=1; b=2; a=3"),
            (("a", "1"), ("b", "2"), ("a", "3")),
        )

    def test_quoted_value_with_separators(self) -> None:
        self.assertEqual(
            parse_kv_params('name="a;b=c d"'),
            (("name", "a;b=c d"),),
        )

    def test_empty_quoted_string(self) -> None:
        self.assertEqual(parse_kv_params('k=""'), (("k", ""),))

    def test_escaped_quote_and_backslash(self) -> None:
        self.assertEqual(
            parse_kv_params(r'k="say \"hi\""'),
            (("k", 'say "hi"'),),
        )
        self.assertEqual(parse_kv_params(r'k="a\\b"'), (("k", "a\\b"),))

    def test_escaped_ordinary_character_is_unescaped(self) -> None:
        self.assertEqual(parse_kv_params(r'k="\a\ b"'), (("k", "a b"),))

    def test_quoted_tab_and_obs_text_are_allowed(self) -> None:
        self.assertEqual(parse_kv_params('k="a\tb"'), (("k", "a\tb"),))
        self.assertEqual(parse_kv_params('k="\u00e9"'), (("k", "\u00e9"),))

    def test_ows_around_semicolons_and_ends(self) -> None:
        self.assertEqual(
            parse_kv_params(" \t a=1 \t ;\tb=2\t "),
            (("a", "1"), ("b", "2")),
        )

    def test_token_special_characters(self) -> None:
        self.assertEqual(
            parse_kv_params("!#$%&'*+-.^_`|~=x9"),
            (("!#$%&'*+-.^_`|~", "x9"),),
        )

    def test_case_is_preserved(self) -> None:
        self.assertEqual(parse_kv_params("Charset=UTF-8"), (("Charset", "UTF-8"),))

    def test_quoted_value_followed_by_more_parameters(self) -> None:
        self.assertEqual(
            parse_kv_params('a="x y";b=z'),
            (("a", "x y"), ("b", "z")),
        )

    def test_deterministic(self) -> None:
        text = 'a="1";b=2'
        self.assertEqual(parse_kv_params(text), parse_kv_params(text))


class TestEmptyInput(unittest.TestCase):
    def test_empty_and_whitespace_only_return_empty_tuple(self) -> None:
        for text in ("", "   ", " \t "):
            self.assertEqual(parse_kv_params(text), ())


class TestUnclosedAndQuotingErrors(unittest.TestCase):
    def test_unclosed_quote_is_rejected(self) -> None:
        for text in ('k="abc', 'k="', 'a=1;k="abc', 'k="abc\\"'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "unclosed quoted string"):
                    parse_kv_params(text)

    def test_unclosed_quote_reports_start_offset(self) -> None:
        with self.assertRaisesRegex(ValueError, "offset 6"):
            parse_kv_params('a=1;k="abc')

    def test_trailing_backslash_inside_quote_is_unclosed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unclosed quoted string"):
            parse_kv_params('k="abc\\')

    def test_control_character_in_quoted_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid character"):
            parse_kv_params('k="a\nb"')

    def test_del_character_in_quoted_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid character"):
            parse_kv_params('k="a\x7fb"')

    def test_invalid_quoted_pair_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "quoted-pair"):
            parse_kv_params('k="a\\\x01"')

    def test_quote_in_middle_of_token_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_kv_params('k=a"b"')

    def test_error_message_does_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_kv_params('token=hunter2;k="oops')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestMalformedStructure(unittest.TestCase):
    def test_missing_name(self) -> None:
        for text in ("=value", "a=1;=2", "a=1; ;b=2"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "parameter name"):
                    parse_kv_params(text)

    def test_missing_equals(self) -> None:
        for text in ("flag", "a=1;flag", "a = 1"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "'='"):
                    parse_kv_params(text)

    def test_missing_value(self) -> None:
        for text in ("a=", "a=1;b=", "a=;b=2"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "parameter value"):
                    parse_kv_params(text)

    def test_missing_separator_between_parameters(self) -> None:
        for text in ("a=1 b=2", 'a="x"b=2', "a=1,b=2"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "';'"):
                    parse_kv_params(text)

    def test_trailing_and_doubled_semicolons_are_rejected(self) -> None:
        for text in ("a=1;", "a=1;;b=2", "a=1; ;"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_kv_params(text)

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_kv_params(b"a=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_kv_params(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

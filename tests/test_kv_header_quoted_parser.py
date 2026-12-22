import unittest

from repo_ready.kv_header_quoted_parser import KvHeaderError, parse_kv_header


class TestParsing(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        for value in ("", "  \t ", ";", " ; ; "):
            with self.subTest(value=value):
                self.assertEqual(parse_kv_header(value), [])

    def test_tokens_keep_order_and_value_case(self) -> None:
        self.assertEqual(
            parse_kv_header("Charset=UTF-8; q=0.5"),
            [("charset", "UTF-8"), ("q", "0.5")],
        )

    def test_every_token_character(self) -> None:
        token = "!#$%&'*+-.^_`|~09AZaz"
        self.assertEqual(parse_kv_header(f"{token}={token}"), [(token.lower(), token)])

    def test_optional_whitespace(self) -> None:
        self.assertEqual(
            parse_kv_header(' \ta \t= \t1 \t; \tb="2" \t'),
            [("a", "1"), ("b", "2")],
        )

    def test_empty_elements_are_ignored(self) -> None:
        self.assertEqual(parse_kv_header(";a=1;; ;b=2;"), [("a", "1"), ("b", "2")])

    def test_repeated_names_are_preserved(self) -> None:
        self.assertEqual(parse_kv_header("a=1;A=2"), [("a", "1"), ("a", "2")])

    def test_comma_delimiter(self) -> None:
        self.assertEqual(
            parse_kv_header('realm="a,b;c", ,qop=auth', delimiter=","),
            [("realm", "a,b;c"), ("qop", "auth")],
        )


class TestQuotedStrings(unittest.TestCase):
    def assert_value(self, raw: str, expected: str) -> None:
        self.assertEqual(parse_kv_header(raw), [("a", expected)])

    def test_empty_string(self) -> None:
        self.assert_value('a=""', "")

    def test_separators_are_literal(self) -> None:
        self.assert_value('a=" x; y=z, "', " x; y=z, ")

    def test_escaped_quote_and_backslash(self) -> None:
        self.assert_value(r'a="say \"hi\" C:\\tmp"', 'say "hi" C:\\tmp')

    def test_escape_keeps_next_character_literally(self) -> None:
        self.assert_value(r'a="\n\t\;"', "nt;")

    def test_trailing_escaped_backslash(self) -> None:
        self.assertEqual(parse_kv_header(r'a="x\\";b=2'), [("a", "x\\"), ("b", "2")])

    def test_tab_and_obs_text(self) -> None:
        self.assert_value('a="\t\x80\xe9\xff\\\xe9"', "\t\x80\xe9\xff\xe9")


class TestRejection(unittest.TestCase):
    def assert_rejected(self, value: str, position: int, message: str) -> None:
        with self.subTest(value=value):
            with self.assertRaises(KvHeaderError) as caught:
                parse_kv_header(value)
            self.assertEqual(caught.exception.position, position)
            self.assertEqual(str(caught.exception), f"{message} at position {position}")

    def test_unclosed_quotes(self) -> None:
        for value in ('a="', 'a="abc', 'a="abc;b=2', 'a="abc\\"', 'a="abc\\', 'a="\\\\\\"'):
            self.assert_rejected(value, 2, "unclosed quoted string")

    def test_invalid_quoted_characters(self) -> None:
        for char in ("\r", "\n", "\x00", "\x1f", "\x7f", "\u0100"):
            self.assert_rejected(f'a="{char}"', 3, "invalid character in quoted string")
            self.assert_rejected(f'a="\\{char}"', 4, "invalid character in quoted string")

    def test_missing_name(self) -> None:
        self.assert_rejected("=1", 0, "expected parameter name")
        self.assert_rejected('"a"=1', 0, "expected parameter name")
        self.assert_rejected("a=1;\r\nb=2", 4, "expected parameter name")

    def test_missing_equals(self) -> None:
        self.assert_rejected("a", 1, "expected '='")
        self.assert_rejected("a;b=1", 1, "expected '='")
        self.assert_rejected("a b=1", 2, "expected '='")

    def test_missing_or_invalid_value(self) -> None:
        for value in ("a=", "a=;b=1", "a=@", "a=\xe9"):
            self.assert_rejected(value, 2, "expected parameter value")

    def test_text_after_value(self) -> None:
        self.assert_rejected("a=1 2", 4, "expected ';'")
        self.assert_rejected('a="1"2', 5, "expected ';'")
        self.assert_rejected('a=1"', 3, "expected ';'")
        self.assert_rejected("a=1,b=2", 3, "expected ';'")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_kv_header('a="')

    def test_invalid_arguments(self) -> None:
        for value in (None, b"a=1"):
            with self.assertRaises(TypeError):
                parse_kv_header(value)
        for delimiter in ("", "&", ";,", None):
            with self.assertRaises(ValueError):
                parse_kv_header("a=1", delimiter=delimiter)


if __name__ == "__main__":
    unittest.main()

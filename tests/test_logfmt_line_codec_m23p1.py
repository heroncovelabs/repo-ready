import unittest

from repo_ready.logfmt_line_codec_m23p1 import decode_logfmt, encode_logfmt, validate_key


class TestValidateKey(unittest.TestCase):
    def test_accepts_valid_keys(self) -> None:
        for key in ("level", "_x", "http.status-code", "a_b.c-9"):
            with self.subTest(key=key):
                self.assertEqual(validate_key(key), key)

    def test_rejects_invalid_keys(self) -> None:
        for key in ("", "1a", "-x", "a b", "a=b", "a\"b", "é", "a/b"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_key(key)

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(ValueError):
            validate_key(3)


class TestEncodeLogfmt(unittest.TestCase):
    def test_bare_and_quoted_values(self) -> None:
        self.assertEqual(
            encode_logfmt({"level": "info", "msg": "hello world"}),
            'level=info msg="hello world"',
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(encode_logfmt({}), "")

    def test_non_string_values(self) -> None:
        self.assertEqual(encode_logfmt({"a": 1, "b": True, "c": False, "d": 2.5}), "a=1 b=true c=false d=2.5")

    def test_empty_value_is_quoted(self) -> None:
        self.assertEqual(encode_logfmt({"empty": ""}), 'empty=""')

    def test_quote_and_backslash_escaped(self) -> None:
        self.assertEqual(encode_logfmt({"q": 'say "hi"'}), 'q="say \\"hi\\""')
        self.assertEqual(encode_logfmt({"p": "a\\b c"}), 'p="a\\\\b c"')

    def test_newline_and_tab_escaped(self) -> None:
        self.assertEqual(encode_logfmt({"m": "a\nb\tc\rd"}), 'm="a\\nb\\tc\\rd"')

    def test_keeps_mapping_order(self) -> None:
        self.assertEqual(encode_logfmt({"z": "1", "a": "2"}), "z=1 a=2")

    def test_rejects_invalid_key(self) -> None:
        for key in ("", "bad key", "1x", "k=v"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                encode_logfmt({key: "v"})

    def test_rejects_unsupported_value_type(self) -> None:
        for value in (None, [1], {"x": 1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_logfmt({"k": value})

    def test_rejects_unencodable_control_character(self) -> None:
        with self.assertRaises(ValueError):
            encode_logfmt({"k": "a\x01b"})
        with self.assertRaises(ValueError):
            encode_logfmt({"k": "a\x7fb"})


class TestDecodeLogfmt(unittest.TestCase):
    def test_bare_pairs(self) -> None:
        self.assertEqual(decode_logfmt("a=1 b=two"), {"a": "1", "b": "two"})

    def test_quoted_value_with_escapes(self) -> None:
        self.assertEqual(
            decode_logfmt('msg="say \\"hi\\"" path="a\\\\b" x="l1\\nl2\\tend"'),
            {"msg": 'say "hi"', "path": "a\\b", "x": "l1\nl2\tend"},
        )

    def test_quoted_value_keeps_spaces(self) -> None:
        self.assertEqual(decode_logfmt('a="  x  y "'), {"a": "  x  y "})

    def test_empty_and_blank_lines(self) -> None:
        self.assertEqual(decode_logfmt(""), {})
        self.assertEqual(decode_logfmt("   "), {})

    def test_empty_bare_value_and_quoted_empty(self) -> None:
        self.assertEqual(decode_logfmt('a= b=""'), {"a": "", "b": ""})

    def test_runs_of_spaces_and_edges(self) -> None:
        self.assertEqual(decode_logfmt('  a=1   b="2"  '), {"a": "1", "b": "2"})

    def test_value_may_contain_equals(self) -> None:
        self.assertEqual(decode_logfmt("expr=a=b"), {"expr": "a=b"})

    def test_keeps_input_order(self) -> None:
        self.assertEqual(list(decode_logfmt("z=1 a=2 m=3")), ["z", "a", "m"])

    def test_rejects_token_without_equals(self) -> None:
        for line in ("foo", "a=1 foo", "a=1 foo=2 bar"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                decode_logfmt(line)

    def test_rejects_invalid_key(self) -> None:
        for line in ("1a=2", "a$b=1", "=1", "a.b/c=1"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                decode_logfmt(line)

    def test_rejects_duplicate_key(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt("a=1 b=2 a=3")

    def test_rejects_unterminated_quote(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a="open')

    def test_rejects_dangling_escape(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a="x\\')

    def test_rejects_unknown_escape(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a="x\\q"')

    def test_rejects_text_after_closing_quote(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a="x"b=1')

    def test_rejects_quote_inside_bare_value(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a=x"y')

    def test_rejects_raw_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt('a="x\ty"')
        with self.assertRaises(ValueError):
            decode_logfmt("a=x\ny")

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt(None)  # type: ignore[arg-type]


class TestRoundTrip(unittest.TestCase):
    def test_round_trip_preserves_strings(self) -> None:
        fields = {
            "level": "warning",
            "msg": 'quote " back \\ new\nline\ttab',
            "empty": "",
            "spaced": "a b",
            "url": "https://example.com/x?y=1",
        }
        self.assertEqual(decode_logfmt(encode_logfmt(fields)), fields)

    def test_round_trip_of_non_strings_gives_strings(self) -> None:
        self.assertEqual(decode_logfmt(encode_logfmt({"n": 7, "ok": True})), {"n": "7", "ok": "true"})


if __name__ == "__main__":
    unittest.main()

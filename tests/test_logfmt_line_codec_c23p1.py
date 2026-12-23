import unittest

from repo_ready.logfmt_line_codec_c23p1 import (
    LogfmtError,
    decode_line,
    encode_line,
    is_valid_key,
)


class TestKeys(unittest.TestCase):
    def test_valid_keys(self) -> None:
        for key in ("a", "_", "A9", "http.status", "req-id", "a_b"):
            with self.subTest(key=key):
                self.assertTrue(is_valid_key(key))

    def test_invalid_keys(self) -> None:
        for key in ("", "9a", "-a", ".a", "a b", "a=b", 'a"', "é", "a\n", None, 1):
            with self.subTest(key=key):
                self.assertFalse(is_valid_key(key))


class TestEncode(unittest.TestCase):
    def test_plain_values_keep_order(self) -> None:
        line = encode_line({"level": "info", "a": "1", "path": "C:/x"})
        self.assertEqual(line, "level=info a=1 path=C:/x")

    def test_none_and_empty(self) -> None:
        self.assertEqual(encode_line({"debug": None, "msg": ""}), 'debug msg=""')

    def test_empty_mapping(self) -> None:
        self.assertEqual(encode_line({}), "")

    def test_quoting_and_escapes(self) -> None:
        cases = {
            "two words": '"two words"',
            "a=b": '"a=b"',
            'say "hi"': '"say \\"hi\\""',
            "back\\slash": '"back\\\\slash"',
            "a\nb\rc\td": '"a\\nb\\rc\\td"',
            "\x00\x7f\x85\u2028": '"\\u0000\\u007f\\u0085\\u2028"',
            "héllo\U0001f600": "héllo\U0001f600",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(encode_line({"k": value}), "k=" + expected)

    def test_invalid_key(self) -> None:
        for key in ("bad key", 1):
            with self.subTest(key=key), self.assertRaises(LogfmtError) as caught:
                encode_line({key: "v"})
            self.assertIsNone(caught.exception.column)

    def test_lone_surrogate_value(self) -> None:
        with self.assertRaises(LogfmtError):
            encode_line({"k": "\ud800"})

    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            encode_line([("k", "v")])
        for value in (1, True, b"x"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode_line({"k": value})


class TestDecode(unittest.TestCase):
    def test_basic_pairs(self) -> None:
        decoded = decode_line('level=info msg="hello world" debug empty=')
        self.assertEqual(
            decoded,
            {"level": "info", "msg": "hello world", "debug": None, "empty": ""},
        )
        self.assertEqual(list(decoded), ["level", "msg", "debug", "empty"])

    def test_separators_and_line_endings(self) -> None:
        for line in ("  a=1 \t b=2  ", "a=1 b=2\n", "a=1 b=2\r\n"):
            with self.subTest(line=line):
                self.assertEqual(decode_line(line), {"a": "1", "b": "2"})

    def test_blank_lines(self) -> None:
        for line in ("", "   ", "\n", "\r\n"):
            with self.subTest(line=line):
                self.assertEqual(decode_line(line), {})

    def test_escapes(self) -> None:
        line = 'k="\\\\ \\" \\n \\r \\t \\u00e9 \\u00E9"'
        self.assertEqual(decode_line(line), {"k": '\\ " \n \r \t é é'})

    def test_surrogate_pair(self) -> None:
        self.assertEqual(decode_line('k="\\ud83d\\ude00"'), {"k": "\U0001f600"})

    def test_unquoted_backslash_is_literal(self) -> None:
        self.assertEqual(decode_line("p=C:\\new"), {"p": "C:\\new"})

    def test_malformed_lines_report_column(self) -> None:
        cases = [
            ("=v", 1),
            ("a=1 9b=2", 5),
            ('"a"=1', 1),
            ("a=1 a=2", 5),
            ("a a", 3),
            ("a=b=c", 4),
            ('a=b"c', 4),
            ("a=b\x00", 4),
            ("a=1\nb=2", 4),
            ("a=1\r", 4),
            ('a="open', 3),
            ('a="open\\', 3),
            ('a="open\\"', 3),
            ('a="x"b=1', 6),
            ('a="\\x"', 4),
            ('a="\\u12"', 4),
            ('a="\\u+123"', 4),
            ('a="\\ud800"', 4),
            ('a="\\udc00"', 4),
            ('a="\\ud800\\u0041"', 4),
            ('a="\t"', 4),
            ('a="\ud800"', 4),
            ("a=\ud800", 3),
        ]
        for line, column in cases:
            with self.subTest(line=line):
                with self.assertRaises(LogfmtError) as caught:
                    decode_line(line)
                self.assertEqual(caught.exception.column, column)

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            decode_line(b"a=1")


class TestRoundTrip(unittest.TestCase):
    def test_every_low_code_point(self) -> None:
        pairs = {"v": "".join(map(chr, range(0x250))) + "\u2028\u2029\U0010ffff"}
        line = encode_line(pairs)
        self.assertEqual(len(line.splitlines()), 1)
        self.assertEqual(decode_line(line), pairs)

    def test_mixed_pairs(self) -> None:
        pairs = {"z": None, "a": "", "m": ' "=\\ ', "n": "plain"}
        decoded = decode_line(encode_line(pairs))
        self.assertEqual(list(decoded.items()), list(pairs.items()))


if __name__ == "__main__":
    unittest.main()

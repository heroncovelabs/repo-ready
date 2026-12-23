import unittest
from types import MappingProxyType

from repo_ready.logfmt_line_codec_n23p1 import (
    LogfmtError,
    decode_logfmt_line,
    encode_logfmt_line,
)


class TestEncode(unittest.TestCase):
    def test_bare_values_keep_insertion_order(self) -> None:
        self.assertEqual(
            encode_logfmt_line({"level": "info", "a.b-c_1": "x/y:z"}),
            "level=info a.b-c_1=x/y:z",
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(encode_logfmt_line({}), "")

    def test_any_mapping_is_accepted(self) -> None:
        self.assertEqual(encode_logfmt_line(MappingProxyType({"_k": "v"})), "_k=v")

    def test_values_needing_quotes(self) -> None:
        cases = {
            "": 'k=""',
            "a b": 'k="a b"',
            "a=b": 'k="a=b"',
            'say "hi"': 'k="say \\"hi\\""',
            "C:\\tmp": 'k="C:\\\\tmp"',
            "a\nb\rc\td": 'k="a\\nb\\rc\\td"',
            "\x00\x1f\x7f\x85\u2028\u2029": 'k="\\u0000\\u001f\\u007f\\u0085\\u2028\\u2029"',
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(encode_logfmt_line({"k": value}), expected)

    def test_unicode_stays_literal(self) -> None:
        self.assertEqual(encode_logfmt_line({"k": "é\U0001f600"}), "k=é\U0001f600")

    def test_invalid_keys(self) -> None:
        for key in ("", "1a", "-a", ".a", "a b", "a=b", 'a"', "é", "a\n"):
            with self.subTest(key=key), self.assertRaises(LogfmtError):
                encode_logfmt_line({key: "v"})

    def test_invalid_types(self) -> None:
        for fields in (None, [("a", "b")], "a=b", {1: "v"}, {"k": 1}, {"k": None}):
            with self.subTest(fields=fields), self.assertRaises(TypeError):
                encode_logfmt_line(fields)


class TestDecode(unittest.TestCase):
    def test_bare_and_quoted_values(self) -> None:
        result = decode_logfmt_line('level=info msg="hello world" code=200')

        self.assertEqual(result, {"level": "info", "msg": "hello world", "code": "200"})
        self.assertEqual(list(result), ["level", "msg", "code"])

    def test_blank_lines(self) -> None:
        for line in ("", "   ", "\t \t", "\n", "\r\n"):
            with self.subTest(line=line):
                self.assertEqual(decode_logfmt_line(line), {})

    def test_separators_and_line_terminators(self) -> None:
        for line in ("  a=1 \t  b=2  ", "a=1 b=2\n", "a=1\tb=2\r\n"):
            with self.subTest(line=line):
                self.assertEqual(decode_logfmt_line(line), {"a": "1", "b": "2"})

    def test_empty_values(self) -> None:
        self.assertEqual(
            decode_logfmt_line('a= b="" c d='),
            {"a": "", "b": "", "c": "", "d": ""},
        )

    def test_escapes(self) -> None:
        line = 'k="\\" \\\\ \\n \\r \\t \\u0041\\u00E9"'

        self.assertEqual(decode_logfmt_line(line), {"k": '" \\ \n \r \t Aé'})

    def test_backslash_in_bare_value_is_literal(self) -> None:
        self.assertEqual(decode_logfmt_line("p=C:\\new"), {"p": "C:\\new"})

    def test_invalid_lines(self) -> None:
        lines = (
            "=v",
            "1a=v",
            '"a"=v',
            "a$=v",
            "a =v",
            "a=1 a=2",
            "a a",
            "a=b=c",
            'a=b"c',
            'a="open',
            'a="open\\',
            'a="open\\"',
            'a="x"y',
            'a="x""',
            'a="\\x"',
            'a="\\u12"',
            'a="\\u12G4"',
            'a="\\ud800"',
            'a="x\ty"',
            'a="x\ny"',
            "a=x\x00",
            "a=1\r",
            "a=1\nb=2",
        )
        for line in lines:
            with self.subTest(line=line), self.assertRaises(LogfmtError):
                decode_logfmt_line(line)

    def test_error_reports_column(self) -> None:
        with self.assertRaisesRegex(LogfmtError, "duplicate key 'a' at column 5"):
            decode_logfmt_line("a=1 a=2")

    def test_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            decode_logfmt_line("=")

    def test_invalid_types(self) -> None:
        for line in (None, b"a=1", 1):
            with self.subTest(line=line), self.assertRaises(TypeError):
                decode_logfmt_line(line)


class TestRoundTrip(unittest.TestCase):
    def test_every_low_code_point_round_trips(self) -> None:
        fields = {"all": "".join(map(chr, range(0x100))) + "\u2028\u2029\U0001f600", "e": ""}

        line = encode_logfmt_line(fields)

        self.assertNotIn("\n", line)
        self.assertEqual(decode_logfmt_line(line), fields)
        self.assertEqual(encode_logfmt_line(decode_logfmt_line(line)), line)


if __name__ == "__main__":
    unittest.main()

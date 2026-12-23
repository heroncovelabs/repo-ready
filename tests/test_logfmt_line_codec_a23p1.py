import unittest

from repo_ready.logfmt_line_codec_a23p1 import (
    LogfmtError,
    decode_line,
    encode_line,
    validate_key,
)


class TestEncode(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(encode_line({"a": "b", "n": 3}), "a=b n=3")

    def test_empty(self) -> None:
        self.assertEqual(encode_line({}), "")
        self.assertEqual(encode_line([("a", "")]), "a=")
        self.assertEqual(encode_line([("a", None)]), "a=")

    def test_types(self) -> None:
        self.assertEqual(encode_line({"t": True, "f": False, "x": 1.5}), "t=true f=false x=1.5")

    def test_quoting_and_escapes(self) -> None:
        self.assertEqual(encode_line({"m": "a b"}), 'm="a b"')
        self.assertEqual(encode_line({"m": 'q"\\'}), 'm="q\\"\\\\"')
        self.assertEqual(encode_line({"m": "a\nb\tc\r"}), 'm="a\\nb\\tc\\r"')
        self.assertEqual(encode_line({"m": "a=b"}), 'm="a=b"')
        self.assertEqual(encode_line({"m": "\x01"}), 'm="\\u0001"')

    def test_order_preserved(self) -> None:
        self.assertEqual(encode_line([("z", 1), ("a", 2)]), "z=1 a=2")

    def test_errors(self) -> None:
        for bad in ["", "1a", "a b", "a=b", 'a"', "é"]:
            with self.assertRaises(LogfmtError):
                encode_line({bad: "v"})
        with self.assertRaises(LogfmtError):
            encode_line([("a", 1), ("a", 2)])
        with self.assertRaises(LogfmtError):
            encode_line({"a": float("nan")})
        with self.assertRaises(LogfmtError):
            encode_line({"a": [1]})  # type: ignore[dict-item]
        with self.assertRaises(LogfmtError):
            encode_line([("a",)])  # type: ignore[list-item]

    def test_validate_key(self) -> None:
        self.assertEqual(validate_key("a.b-c_1"), "a.b-c_1")
        with self.assertRaises(LogfmtError):
            validate_key("")


class TestDecode(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(decode_line("a=b  c=d"), {"a": "b", "c": "d"})
        self.assertEqual(list(decode_line("z=1 a=2")), ["z", "a"])

    def test_empty(self) -> None:
        self.assertEqual(decode_line(""), {})
        self.assertEqual(decode_line("   "), {})
        self.assertEqual(decode_line("a= b=1"), {"a": "", "b": "1"})
        self.assertEqual(decode_line('a=""'), {"a": ""})
        self.assertEqual(decode_line("a="), {"a": ""})

    def test_quoted(self) -> None:
        self.assertEqual(decode_line('m="a b" k=v'), {"m": "a b", "k": "v"})
        self.assertEqual(decode_line('m="a\\nb\\t\\"\\\\"'), {"m": 'a\nb\t"\\'})
        self.assertEqual(decode_line('m="\\u0041\\u00e9"'), {"m": "Aé"})
        self.assertEqual(decode_line('m="a=b"'), {"m": "a=b"})

    def test_roundtrip(self) -> None:
        data = {"msg": 'he said "hi"\n\\ ok', "e": "", "c": "\x7f\x00", "u": "é ü"}
        self.assertEqual(decode_line(encode_line(data)), data)

    def test_errors(self) -> None:
        bad_lines = [
            "novalue",
            "a=1 b",
            "=v",
            "1a=v",
            "a=1 a=2",
            'a="unterminated',
            'a="x\\',
            'a="\\q"',
            'a="\\u12"',
            'a="\\uzzzz"',
            'a="\\ud800"',
            'a="x"y',
            "a=b=c",
            'a=b"c',
            "a=b\\c",
            "a=1\nb=2",
            'a="x\ty"',
            "a\x00b=1",
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(LogfmtError):
                    decode_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(LogfmtError):
            decode_line(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

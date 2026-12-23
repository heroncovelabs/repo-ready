import unittest

from repo_ready.logfmt_line_codec_a23p1_d23m2_060 import (
    LogfmtError,
    decode_line,
    encode_line,
    validate_key,
)


class TestEncode(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(encode_line({"a": "b", "n": 3, "f": 1.5}), "a=b n=3 f=1.5")

    def test_empty_mapping(self) -> None:
        self.assertEqual(encode_line({}), "")

    def test_bool_none(self) -> None:
        self.assertEqual(encode_line({"a": True, "b": False, "c": None}), 'a=true b=false c=""')

    def test_quoting_and_escapes(self) -> None:
        self.assertEqual(encode_line({"m": "hi there"}), 'm="hi there"')
        self.assertEqual(encode_line({"m": 'a"b\\c\n\t\r'}), 'm="a\\"b\\\\c\\n\\t\\r"')
        self.assertEqual(encode_line({"m": "a=b"}), 'm="a=b"')

    def test_errors(self) -> None:
        for bad in ("", "1a", "a b", "a=b", 'a"', "é"):
            with self.assertRaises(LogfmtError):
                encode_line({bad: "x"})
        with self.assertRaises(LogfmtError):
            encode_line({"a": "\x00"})
        with self.assertRaises(LogfmtError):
            encode_line({"a": "\x7f"})
        with self.assertRaises(LogfmtError):
            encode_line({"a": [1]})  # type: ignore[dict-item]
        with self.assertRaises(LogfmtError):
            encode_line([("a", "b")])  # type: ignore[arg-type]


class TestDecode(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(decode_line("a=b  c=d\te=f"), {"a": "b", "c": "d", "e": "f"})

    def test_empty(self) -> None:
        self.assertEqual(decode_line(""), {})
        self.assertEqual(decode_line("   "), {})

    def test_empty_values(self) -> None:
        self.assertEqual(decode_line('a= b=""'), {"a": "", "b": ""})

    def test_quoted(self) -> None:
        self.assertEqual(decode_line(r'm="a \"b\" \\ \n\t\r =x"'), {"m": 'a "b" \\ \n\t\r =x'})

    def test_order(self) -> None:
        self.assertEqual(list(decode_line("z=1 a=2")), ["z", "a"])

    def test_roundtrip(self) -> None:
        data = {"k": 'we"ird \\ \n val', "e": "", "x.y-z": "=="}
        self.assertEqual(decode_line(encode_line(data)), data)

    def test_errors(self) -> None:
        bad = [
            "novalue",
            "=v",
            "1a=b",
            "a=b a=c",
            'a="open',
            'a="x\\',
            r'a="\q"',
            'a="x"y',
            'a=b"c',
            "a=b=c",
            r"a=b\c",
            "a=b\x01",
            'a="x\x01"',
            "a=b\nc=d",
            "a b=c",
        ]
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(LogfmtError):
                    decode_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(LogfmtError):
            decode_line(None)  # type: ignore[arg-type]


class TestValidateKey(unittest.TestCase):
    def test_valid(self) -> None:
        for k in ("a", "_a", "a.b", "a-b", "A1"):
            self.assertEqual(validate_key(k), k)

    def test_invalid(self) -> None:
        for k in ("", "-a", "a=", "a b"):
            with self.assertRaises(LogfmtError):
                validate_key(k)


if __name__ == "__main__":
    unittest.main()

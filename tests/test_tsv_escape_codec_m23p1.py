import unittest

from repo_ready.tsv_escape_codec_m23p1 import (
    TsvDecodeError,
    decode_row,
    decode_rows,
    encode_row,
    encode_rows,
)


class TestEncodeRow(unittest.TestCase):
    def test_plain_fields(self) -> None:
        self.assertEqual(encode_row(["a", "b", "c"]), "a\tb\tc")
        self.assertEqual(encode_row(("a", "b")), "a\tb")

    def test_escapes(self) -> None:
        self.assertEqual(encode_row(["a\tb", "c\nd", "e\\f"]), "a\\tb\tc\\nd\te\\\\f")

    def test_literal_backslash_sequence(self) -> None:
        self.assertEqual(encode_row(["\\t"]), "\\\\t")

    def test_empty_fields(self) -> None:
        self.assertEqual(encode_row([""]), "")
        self.assertEqual(encode_row(["", "", ""]), "\t\t")

    def test_other_characters_unchanged(self) -> None:
        self.assertEqual(encode_row(["\r é \x00"]), "\r é \x00")

    def test_empty_row_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode_row([])

    def test_invalid_types(self) -> None:
        for value in ("abc", b"abc", None, {"a"}, ["a", 1], [None], [b"a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode_row(value)


class TestDecodeRow(unittest.TestCase):
    def test_plain_fields(self) -> None:
        self.assertEqual(decode_row("a\tb\tc"), ["a", "b", "c"])

    def test_escapes(self) -> None:
        self.assertEqual(decode_row("a\\tb\tc\\nd\te\\\\f"), ["a\tb", "c\nd", "e\\f"])

    def test_adjacent_escapes(self) -> None:
        self.assertEqual(decode_row("\\\\t"), ["\\t"])
        self.assertEqual(decode_row("\\\\\\t"), ["\\\t"])

    def test_empty_fields(self) -> None:
        self.assertEqual(decode_row(""), [""])
        self.assertEqual(decode_row("\t"), ["", ""])
        self.assertEqual(decode_row("\ta\t\t"), ["", "a", "", ""])

    def test_carriage_return_is_data(self) -> None:
        self.assertEqual(decode_row("a\r"), ["a\r"])

    def test_errors_report_position(self) -> None:
        cases = [
            ("ab\\x", 3),
            ("a\tb\\", 4),
            ("\\\\\\", 3),
            ("a\\\tb", 2),
            ("ab\ncd", 3),
        ]
        for text, column in cases:
            with self.subTest(text=text):
                with self.assertRaises(TsvDecodeError) as caught:
                    decode_row(text)
                self.assertEqual((caught.exception.line, caught.exception.column), (1, column))

    def test_error_is_value_error_with_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown escape 'r' at line 1, column 1"):
            decode_row("\\r")

    def test_invalid_types(self) -> None:
        for value in (None, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                decode_row(value)


class TestRows(unittest.TestCase):
    def test_encode_rows(self) -> None:
        self.assertEqual(encode_rows([["a", "b"], ["c"]]), "a\tb\nc\n")
        self.assertEqual(encode_rows([]), "")
        self.assertEqual(encode_rows([[""], [""]]), "\n\n")

    def test_decode_rows(self) -> None:
        self.assertEqual(decode_rows("a\tb\nc\n"), [["a", "b"], ["c"]])
        self.assertEqual(decode_rows("a\tb\nc"), [["a", "b"], ["c"]])
        self.assertEqual(decode_rows(""), [])
        self.assertEqual(decode_rows("\n"), [[""]])
        self.assertEqual(decode_rows("a\n\n"), [["a"], [""]])

    def test_round_trip(self) -> None:
        rows = [["", "\t", "\n", "\\"], ["\\n", "a\r"], [""]]
        self.assertEqual(decode_rows(encode_rows(rows)), rows)
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(decode_row(encode_row(row)), row)

    def test_decode_error_line_number(self) -> None:
        with self.assertRaises(TsvDecodeError) as caught:
            decode_rows("ok\na\tb\\q\n")
        self.assertEqual((caught.exception.line, caught.exception.column), (2, 4))

    def test_encode_rows_errors(self) -> None:
        with self.assertRaises(ValueError):
            encode_rows([["a"], []])
        for value in ("ab", None, ["ab"], [[1]]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode_rows(value)

    def test_decode_rows_invalid_type(self) -> None:
        with self.assertRaises(TypeError):
            decode_rows(None)


if __name__ == "__main__":
    unittest.main()

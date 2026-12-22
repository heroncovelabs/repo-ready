import unittest

from repo_ready.tsv_escape_codec import (
    TsvEscapeError,
    decode_row,
    decode_rows,
    encode_row,
    encode_rows,
    escape_field,
    unescape_field,
)


class TestEscapeField(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_field("hello world"), "hello world")

    def test_empty_string(self) -> None:
        self.assertEqual(escape_field(""), "")

    def test_escapes_special_characters(self) -> None:
        self.assertEqual(escape_field("a\tb"), "a\\tb")
        self.assertEqual(escape_field("a\nb"), "a\\nb")
        self.assertEqual(escape_field("a\rb"), "a\\rb")
        self.assertEqual(escape_field("a\\b"), "a\\\\b")

    def test_backslash_before_letter_is_not_confused_with_escape(self) -> None:
        self.assertEqual(escape_field("\\t"), "\\\\t")
        self.assertEqual(unescape_field(escape_field("\\t")), "\\t")

    def test_unicode_passes_through(self) -> None:
        self.assertEqual(escape_field("café ☃"), "café ☃")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"x", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TsvEscapeError):
                escape_field(bad)  # type: ignore[arg-type]


class TestUnescapeField(unittest.TestCase):
    def test_decodes_all_escapes(self) -> None:
        self.assertEqual(unescape_field("\\t\\n\\r\\\\"), "\t\n\r\\")

    def test_consecutive_backslashes(self) -> None:
        self.assertEqual(unescape_field("\\\\\\\\"), "\\\\")
        self.assertEqual(unescape_field("\\\\n"), "\\n")

    def test_round_trip(self) -> None:
        samples = ["", "x", "\\", "\t", "\n\r", "a\\tb\tc\nd\\", "\\\\\\n", "  lead"]
        for value in samples:
            with self.subTest(value=value):
                self.assertEqual(unescape_field(escape_field(value)), value)

    def test_dangling_backslash(self) -> None:
        with self.assertRaisesRegex(TsvEscapeError, "dangling backslash at index 3"):
            unescape_field("abc\\")

    def test_unknown_escape(self) -> None:
        with self.assertRaisesRegex(TsvEscapeError, "unknown escape"):
            unescape_field("a\\xb")

    def test_raw_control_characters_rejected(self) -> None:
        for bad in ("a\tb", "a\nb", "a\rb"):
            with self.subTest(bad=bad), self.assertRaises(TsvEscapeError):
                unescape_field(bad)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TsvEscapeError):
            unescape_field(None)  # type: ignore[arg-type]


class TestRows(unittest.TestCase):
    def test_encode_simple_row(self) -> None:
        self.assertEqual(encode_row(["a", "b", "c"]), "a\tb\tc")

    def test_encode_escapes_each_field(self) -> None:
        self.assertEqual(encode_row(["a\tb", "c\nd", "e\\f"]), "a\\tb\tc\\nd\te\\\\f")

    def test_empty_fields_preserved(self) -> None:
        cases = [
            [""],
            ["", ""],
            ["", "a", ""],
            ["a", "", "", "b"],
            ["", "", "", ""],
        ]
        for row in cases:
            with self.subTest(row=row):
                line = encode_row(row)
                self.assertEqual(line.count("\t"), len(row) - 1)
                self.assertEqual(decode_row(line), row)

    def test_decode_row_literal(self) -> None:
        self.assertEqual(decode_row("\ta\\tb\t"), ["", "a\tb", ""])
        self.assertEqual(decode_row(""), [""])

    def test_accepts_tuple(self) -> None:
        self.assertEqual(encode_row(("x", "y")), "x\ty")

    def test_round_trip_tricky_rows(self) -> None:
        rows = [
            ["\\", "\t", "\n"],
            ["trailing\\", "\\t literal"],
            ["\r\n", "", "end"],
        ]
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(decode_row(encode_row(row)), row)

    def test_encode_is_deterministic(self) -> None:
        row = ["a\tb", "", "c\\"]
        self.assertEqual(encode_row(row), encode_row(list(row)))

    def test_encode_rejects_empty_row(self) -> None:
        with self.assertRaisesRegex(TsvEscapeError, "at least one field"):
            encode_row([])

    def test_encode_rejects_str_row(self) -> None:
        with self.assertRaises(TsvEscapeError):
            encode_row("abc")  # type: ignore[arg-type]

    def test_encode_rejects_non_sequence(self) -> None:
        with self.assertRaises(TsvEscapeError):
            encode_row(None)  # type: ignore[arg-type]

    def test_encode_rejects_non_str_field(self) -> None:
        with self.assertRaises(TsvEscapeError):
            encode_row(["a", 1])  # type: ignore[list-item]

    def test_decode_row_rejects_raw_newline(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_row("a\nb")

    def test_decode_row_rejects_bad_escape(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_row("ok\tbad\\q")

    def test_decode_row_rejects_non_str(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_row(b"a\tb")  # type: ignore[arg-type]


class TestDocuments(unittest.TestCase):
    def test_encode_rows(self) -> None:
        text = encode_rows([["a", "b"], ["", "c\nd"], [""]])
        self.assertEqual(text, "a\tb\n\tc\\nd\n\n")

    def test_encode_rows_empty(self) -> None:
        self.assertEqual(encode_rows([]), "")

    def test_decode_rows_round_trip(self) -> None:
        rows = [["a", "b"], ["", "c\nd"], [""], ["x\\", "\t"]]
        self.assertEqual(decode_rows(encode_rows(rows)), rows)

    def test_decode_rows_without_final_newline(self) -> None:
        self.assertEqual(decode_rows("a\tb\nc"), [["a", "b"], ["c"]])

    def test_decode_rows_empty_text(self) -> None:
        self.assertEqual(decode_rows(""), [])

    def test_decode_rows_single_empty_row(self) -> None:
        self.assertEqual(decode_rows("\n"), [[""]])

    def test_decode_rows_rejects_carriage_return(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_rows("a\r\nb\n")

    def test_decode_rows_rejects_non_str(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_rows(None)  # type: ignore[arg-type]

    def test_encode_rows_rejects_bad_row(self) -> None:
        with self.assertRaises(TsvEscapeError):
            encode_rows([["ok"], []])


if __name__ == "__main__":
    unittest.main()

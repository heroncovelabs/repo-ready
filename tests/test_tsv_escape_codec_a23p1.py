import unittest

from repo_ready.tsv_escape_codec_a23p1 import (
    decode_field,
    decode_row,
    encode_field,
    encode_row,
)


class TestEncodeField(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(encode_field("hello world"), "hello world")

    def test_empty_string_unchanged(self) -> None:
        self.assertEqual(encode_field(""), "")

    def test_escapes_backslash(self) -> None:
        self.assertEqual(encode_field("a\\b"), "a\\\\b")

    def test_escapes_tab_newline_and_cr(self) -> None:
        self.assertEqual(encode_field("a\tb"), "a\\tb")
        self.assertEqual(encode_field("a\nb"), "a\\nb")
        self.assertEqual(encode_field("a\rb"), "a\\rb")

    def test_escapes_backslash_before_letter_unambiguously(self) -> None:
        # A literal backslash followed by 't' must not turn into a tab escape.
        self.assertEqual(encode_field("\\t"), "\\\\t")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                encode_field(bad)  # type: ignore[arg-type]


class TestDecodeField(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(decode_field("abc"), "abc")

    def test_empty_string(self) -> None:
        self.assertEqual(decode_field(""), "")

    def test_decodes_each_escape(self) -> None:
        self.assertEqual(decode_field("\\\\"), "\\")
        self.assertEqual(decode_field("\\t"), "\t")
        self.assertEqual(decode_field("\\n"), "\n")
        self.assertEqual(decode_field("\\r"), "\r")

    def test_backslash_then_t_is_literal_pair(self) -> None:
        self.assertEqual(decode_field("\\\\t"), "\\t")

    def test_unknown_escape_raises(self) -> None:
        for bad in ("\\x", "\\0", "\\ "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_field(bad)

    def test_trailing_backslash_raises(self) -> None:
        with self.assertRaises(ValueError):
            decode_field("abc\\")

    def test_raw_control_characters_raise(self) -> None:
        for bad in ("a\tb", "a\nb", "a\rb"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_field(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            decode_field(None)  # type: ignore[arg-type]


class TestRoundTrip(unittest.TestCase):
    def test_field_round_trip_hard_cases(self) -> None:
        cases = [
            "",
            "\\",
            "\\\\",
            "\\n",
            "\n",
            "\t\t",
            "a\\tb\nc\rd",
            "trailing\\",
            "unicode é ✓",
        ]
        for value in cases:
            with self.subTest(value=value):
                self.assertEqual(decode_field(encode_field(value)), value)


class TestEncodeRow(unittest.TestCase):
    def test_joins_with_tab(self) -> None:
        self.assertEqual(encode_row(["a", "b", "c"]), "a\tb\tc")

    def test_keeps_empty_fields(self) -> None:
        self.assertEqual(encode_row(["a", "", "b"]), "a\t\tb")
        self.assertEqual(encode_row(["", ""]), "\t")
        self.assertEqual(encode_row(["", "x", ""]), "\tx\t")

    def test_single_empty_field(self) -> None:
        self.assertEqual(encode_row([""]), "")

    def test_escapes_fields_inside_row(self) -> None:
        self.assertEqual(encode_row(["a\tb", "c\\d"]), "a\\tb\tc\\\\d")

    def test_accepts_tuple(self) -> None:
        self.assertEqual(encode_row(("x", "y")), "x\ty")

    def test_empty_row_raises(self) -> None:
        with self.assertRaises(ValueError):
            encode_row([])

    def test_rejects_string_and_non_string_fields(self) -> None:
        with self.assertRaises(TypeError):
            encode_row("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            encode_row(["a", 1])  # type: ignore[list-item]


class TestDecodeRow(unittest.TestCase):
    def test_splits_on_tab(self) -> None:
        self.assertEqual(decode_row("a\tb\tc"), ["a", "b", "c"])

    def test_preserves_empty_fields(self) -> None:
        self.assertEqual(decode_row("a\t\tb"), ["a", "", "b"])
        self.assertEqual(decode_row("\t"), ["", ""])
        self.assertEqual(decode_row("\tx\t"), ["", "x", ""])

    def test_empty_line_is_one_empty_field(self) -> None:
        self.assertEqual(decode_row(""), [""])

    def test_decodes_escapes_per_field(self) -> None:
        self.assertEqual(decode_row("a\\tb\tc\\\\d\\ne"), ["a\tb", "c\\d\ne"])

    def test_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_row("a\tb\n")

    def test_malformed_escape_in_field_raises(self) -> None:
        with self.assertRaises(ValueError):
            decode_row("ok\tbad\\q")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            decode_row(None)  # type: ignore[arg-type]


class TestRowRoundTrip(unittest.TestCase):
    def test_rows_round_trip_without_losing_empty_fields(self) -> None:
        rows = [
            ["id", "name", "note"],
            ["1", "", ""],
            ["", "", ""],
            ["2", "tab\there", "line\nbreak"],
            ["3", "back\\slash", "\\t literal"],
            ["only"],
            [""],
        ]
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(decode_row(encode_row(row)), row)

    def test_encoded_row_has_no_raw_newline(self) -> None:
        line = encode_row(["a\nb", "c\rd", "e\tf"])
        self.assertNotIn("\n", line)
        self.assertNotIn("\r", line)
        self.assertEqual(line.count("\t"), 2)


if __name__ == "__main__":
    unittest.main()

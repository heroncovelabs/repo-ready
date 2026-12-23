import unittest

from repo_ready.tsv_escape_codec_n23p1 import (
    decode_field,
    decode_row,
    encode_field,
    encode_row,
)


class TestEncodeField(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(encode_field("hello world"), "hello world")

    def test_escapes_tab_newline_cr_and_backslash(self) -> None:
        self.assertEqual(encode_field("a\tb"), "a\\tb")
        self.assertEqual(encode_field("a\nb"), "a\\nb")
        self.assertEqual(encode_field("a\rb"), "a\\rb")
        self.assertEqual(encode_field("a\\b"), "a\\\\b")

    def test_backslash_before_letter_is_doubled(self) -> None:
        self.assertEqual(encode_field("\\t"), "\\\\t")

    def test_empty_string_stays_empty(self) -> None:
        self.assertEqual(encode_field(""), "")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, b"x", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                encode_field(bad)  # type: ignore[arg-type]


class TestDecodeField(unittest.TestCase):
    def test_decodes_each_escape(self) -> None:
        self.assertEqual(decode_field("a\\tb"), "a\tb")
        self.assertEqual(decode_field("a\\nb"), "a\nb")
        self.assertEqual(decode_field("a\\rb"), "a\rb")
        self.assertEqual(decode_field("a\\\\b"), "a\\b")

    def test_escaped_backslash_followed_by_t_is_not_tab(self) -> None:
        self.assertEqual(decode_field("\\\\t"), "\\t")

    def test_empty_string_stays_empty(self) -> None:
        self.assertEqual(decode_field(""), "")

    def test_unknown_escape_raises(self) -> None:
        for bad in ("\\x", "a\\q", "\\0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_field(bad)

    def test_trailing_backslash_raises(self) -> None:
        with self.assertRaises(ValueError):
            decode_field("abc\\")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            decode_field(None)  # type: ignore[arg-type]

    def test_round_trip_field(self) -> None:
        samples = ["", "plain", "\t", "\n", "\r", "\\", "\\t", "a\tb\nc\\d\re", "\\\\"]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(decode_field(encode_field(sample)), sample)


class TestEncodeRow(unittest.TestCase):
    def test_joins_fields_with_tab(self) -> None:
        self.assertEqual(encode_row(["a", "b", "c"]), "a\tb\tc")

    def test_keeps_empty_fields(self) -> None:
        self.assertEqual(encode_row(["a", "", "b"]), "a\t\tb")
        self.assertEqual(encode_row(["", ""]), "\t")
        self.assertEqual(encode_row([""]), "")

    def test_escapes_inside_fields(self) -> None:
        self.assertEqual(encode_row(["x\ty", "z\\"]), "x\\ty\tz\\\\")

    def test_accepts_tuple(self) -> None:
        self.assertEqual(encode_row(("a", "b")), "a\tb")

    def test_empty_sequence_raises(self) -> None:
        with self.assertRaises(ValueError):
            encode_row([])

    def test_rejects_string_and_non_sequence(self) -> None:
        for bad in ("abc", 5, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                encode_row(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_field(self) -> None:
        with self.assertRaises(TypeError):
            encode_row(["a", 1])  # type: ignore[list-item]


class TestDecodeRow(unittest.TestCase):
    def test_splits_on_tab(self) -> None:
        self.assertEqual(decode_row("a\tb\tc"), ["a", "b", "c"])

    def test_preserves_empty_fields(self) -> None:
        self.assertEqual(decode_row("a\t\tb"), ["a", "", "b"])
        self.assertEqual(decode_row("\t"), ["", ""])
        self.assertEqual(decode_row("\t\t"), ["", "", ""])
        self.assertEqual(decode_row("a\t"), ["a", ""])
        self.assertEqual(decode_row("\ta"), ["", "a"])

    def test_empty_line_is_one_empty_field(self) -> None:
        self.assertEqual(decode_row(""), [""])

    def test_decodes_escapes_in_fields(self) -> None:
        self.assertEqual(decode_row("x\\ty\tz\\\\"), ["x\ty", "z\\"])

    def test_raw_line_break_raises(self) -> None:
        for bad in ("a\nb", "a\rb", "a\r\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_row(bad)

    def test_malformed_escape_raises(self) -> None:
        with self.assertRaises(ValueError):
            decode_row("ok\tbad\\")
        with self.assertRaises(ValueError):
            decode_row("\\z\tok")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            decode_row(None)  # type: ignore[arg-type]


class TestRoundTrip(unittest.TestCase):
    def test_row_round_trip_keeps_empty_and_special_fields(self) -> None:
        rows = [
            ["id", "", "name with\ttab", "multi\nline", "back\\slash", ""],
            ["", ""],
            ["single"],
            ["\\", "\t", "\n", "\r"],
        ]
        for row in rows:
            with self.subTest(row=row):
                encoded = encode_row(row)
                self.assertNotIn("\n", encoded)
                self.assertNotIn("\r", encoded)
                self.assertEqual(encoded.count("\t"), len(row) - 1)
                self.assertEqual(decode_row(encoded), row)

    def test_exact_encoding_example(self) -> None:
        self.assertEqual(
            encode_row(["name", "a\tb", "", "c\\d"]),
            "name\ta\\tb\t\tc\\\\d",
        )


if __name__ == "__main__":
    unittest.main()

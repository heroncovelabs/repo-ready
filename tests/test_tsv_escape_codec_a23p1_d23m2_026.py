import unittest

from repo_ready.tsv_escape_codec_a23p1_d23m2_026 import (
    TsvEscapeError,
    decode_row,
    decode_rows,
    encode_row,
    encode_rows,
    escape_field,
    unescape_field,
)


class TestTsvCodec(unittest.TestCase):
    def test_encode_basic(self) -> None:
        self.assertEqual(encode_row(["a", "b"]), "a\tb")

    def test_escapes(self) -> None:
        self.assertEqual(escape_field("a\tb\nc\\d"), "a\\tb\\nc\\\\d")

    def test_empty_fields_preserved(self) -> None:
        for row in (["", ""], ["a", "", "b"], [""], ["", "x", ""]):
            self.assertEqual(decode_row(encode_row(row)), row)
        self.assertEqual(encode_row(["", ""]), "\t")
        self.assertEqual(decode_row(""), [""])

    def test_no_fields(self) -> None:
        self.assertEqual(encode_row([]), "")

    def test_roundtrip_tricky(self) -> None:
        row = ["\\t", "\\", "\t", "\n", "\\\\n", "x\\", "ü"]
        self.assertEqual(decode_row(encode_row(row)), row)

    def test_rows(self) -> None:
        rows = [["a", ""], ["", "b\nc"], [""]]
        text = encode_rows(rows)
        self.assertEqual(text, "a\t\n\tb\\nc\n\n")
        self.assertEqual(decode_rows(text), rows)
        self.assertEqual(encode_rows([]), "")
        self.assertEqual(decode_rows(""), [])

    def test_deterministic(self) -> None:
        self.assertEqual(encode_row(("a", "b\t")), encode_row(["a", "b\t"]))

    def test_errors(self) -> None:
        with self.assertRaises(TsvEscapeError):
            decode_row("a\\")
        with self.assertRaises(TsvEscapeError):
            decode_row("a\\x")
        with self.assertRaises(TsvEscapeError):
            unescape_field("a\tb")
        with self.assertRaises(TsvEscapeError):
            unescape_field("a\nb")
        with self.assertRaises(TsvEscapeError):
            decode_rows("a\tb")
        with self.assertRaises(TsvEscapeError):
            encode_row("abc")
        with self.assertRaises(TsvEscapeError):
            encode_row([1])  # type: ignore[list-item]
        with self.assertRaises(TsvEscapeError):
            decode_row(None)  # type: ignore[arg-type]
        with self.assertRaises(TsvEscapeError):
            decode_rows(b"")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TsvEscapeError, ValueError))


if __name__ == "__main__":
    unittest.main()

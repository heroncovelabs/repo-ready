import unittest

from repo_ready.pg_ddl_copy_stream_chunker import (
    CopyBatch,
    encode_copy_row,
    iter_copy_batches,
)


class TestEncodeCopyRow(unittest.TestCase):
    def test_plain_values_are_tab_separated_and_newline_terminated(self) -> None:
        self.assertEqual(encode_copy_row(["public repo", "Graded"]), b"public repo\tGraded\n")

    def test_none_uses_null_marker(self) -> None:
        self.assertEqual(encode_copy_row(["a", None]), b"a\t\\N\n")
        self.assertEqual(encode_copy_row([None], null=""), b"\n")

    def test_special_characters_are_escaped(self) -> None:
        value = "back\\slash\ttab\nline\rcr\bbs\fff\vvt"
        self.assertEqual(
            encode_copy_row([value]),
            b"back\\\\slash\\ttab\\nline\\rcr\\bbs\\fff\\vvt\n",
        )

    def test_custom_delimiter_is_escaped_inside_values(self) -> None:
        self.assertEqual(
            encode_copy_row(["private repo|x", "y"], delimiter="|"),
            b"private repo\\|x|y\n",
        )

    def test_scalar_types(self) -> None:
        self.assertEqual(
            encode_copy_row([True, False, 42, -7, 1.5]),
            b"t\tf\t42\t-7\t1.5\n",
        )
        self.assertEqual(
            encode_copy_row([float("nan"), float("inf"), float("-inf")]),
            b"NaN\tInfinity\t-Infinity\n",
        )

    def test_utf8_encoding(self) -> None:
        self.assertEqual(encode_copy_row(["café"]), "café\n".encode("utf-8"))

    def test_nul_byte_in_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"row 3, column 1: NUL"):
            encode_copy_row(["ok", "bad\x00value"], row=3)

    def test_unsupported_value_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "column 0: unsupported value type bytes"):
            encode_copy_row([b"raw"])  # type: ignore[list-item]

    def test_record_must_be_non_string_sequence(self) -> None:
        with self.assertRaises(TypeError):
            encode_copy_row("abc")
        with self.assertRaises(TypeError):
            encode_copy_row({"a": 1})  # type: ignore[arg-type]

    def test_empty_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one column"):
            encode_copy_row([])

    def test_invalid_delimiters_are_rejected(self) -> None:
        for delimiter in ["", "ab", "\\", "\n", "\r", "\x00", "a", "5", ".", "é"]:
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(ValueError):
                    encode_copy_row(["x"], delimiter=delimiter)

    def test_invalid_null_markers_are_rejected(self) -> None:
        for null in ["\x00", "N\n", "\r", "a\tb"]:
            with self.subTest(null=null):
                with self.assertRaises(ValueError):
                    encode_copy_row(["x"], null=null)
        with self.assertRaises(TypeError):
            encode_copy_row(["x"], null=None)  # type: ignore[arg-type]


class TestIterCopyBatches(unittest.TestCase):
    def test_empty_input_yields_no_batches(self) -> None:
        self.assertEqual(list(iter_copy_batches([], 10)), [])

    def test_rows_are_packed_greedily_within_limit(self) -> None:
        rows = [["aa"], ["bb"], ["cc"], ["dd"], ["ee"]]
        batches = list(iter_copy_batches(rows, 7))
        self.assertEqual(
            batches,
            [
                CopyBatch(0, 0, 2, b"aa\nbb\n"),
                CopyBatch(1, 2, 2, b"cc\ndd\n"),
                CopyBatch(2, 4, 1, b"ee\n"),
            ],
        )
        self.assertTrue(all(batch.byte_size <= 7 for batch in batches))

    def test_exact_fit_fills_batch(self) -> None:
        batches = list(iter_copy_batches([["aa"], ["bb"], ["cc"]], 6))
        self.assertEqual([batch.payload for batch in batches], [b"aa\nbb\n", b"cc\n"])
        self.assertEqual(batches[0].byte_size, 6)

    def test_concatenated_payloads_equal_encoded_rows(self) -> None:
        rows = [[str(i), "public repo" if i % 2 else None] for i in range(25)]
        batches = list(iter_copy_batches(rows, 40))
        expected = b"".join(encode_copy_row(row, row=i) for i, row in enumerate(rows))
        self.assertEqual(b"".join(batch.payload for batch in batches), expected)
        self.assertEqual(sum(batch.row_count for batch in batches), len(rows))
        self.assertEqual([batch.index for batch in batches], list(range(len(batches))))
        for previous, current in zip(batches, batches[1:]):
            self.assertEqual(current.first_row, previous.first_row + previous.row_count)

    def test_output_is_deterministic(self) -> None:
        rows = [["Graded", i, None] for i in range(10)]
        self.assertEqual(list(iter_copy_batches(rows, 30)), list(iter_copy_batches(rows, 30)))

    def test_accepts_generator_input(self) -> None:
        batches = list(iter_copy_batches((["x"] for _ in range(3)), 4))
        self.assertEqual([batch.payload for batch in batches], [b"x\nx\n", b"x\n"])

    def test_multibyte_characters_count_as_bytes(self) -> None:
        # "é\n" encodes to 3 bytes, so two rows do not fit in 5 bytes.
        batches = list(iter_copy_batches([["é"], ["é"]], 5))
        self.assertEqual([batch.row_count for batch in batches], [1, 1])

    def test_escaping_counts_toward_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "encoded size 3 exceeds max_batch_bytes 2"):
            list(iter_copy_batches([["\t"]], 2))

    def test_oversized_row_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1: encoded size 6 exceeds"):
            list(iter_copy_batches([["a"], ["abcde"]], 5))

    def test_nul_byte_is_rejected_with_row_number(self) -> None:
        with self.assertRaisesRegex(ValueError, r"row 2, column 0: NUL"):
            list(iter_copy_batches([["a"], ["b"], ["\x00"]], 100))

    def test_batches_before_invalid_row_are_streamed(self) -> None:
        stream = iter_copy_batches([["a"], ["b"], ["c\x00"]], 2)
        self.assertEqual(next(stream).payload, b"a\n")
        # The pending batch holding "b" is never emitted once a later row fails.
        with self.assertRaises(ValueError):
            next(stream)

    def test_column_count_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1: expected 2 columns, got 1"):
            list(iter_copy_batches([["a", "b"], ["c"]], 100))

    def test_invalid_max_batch_bytes(self) -> None:
        for bad in [0, -1]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    iter_copy_batches([["a"]], bad)
        for bad in [True, 1.5, "10", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    iter_copy_batches([["a"]], bad)  # type: ignore[arg-type]

    def test_invalid_options_fail_before_consuming_rows(self) -> None:
        with self.assertRaises(ValueError):
            iter_copy_batches([["a"]], 10, delimiter="\\")
        with self.assertRaises(ValueError):
            iter_copy_batches([["a"]], 10, null="\x00")


if __name__ == "__main__":
    unittest.main()

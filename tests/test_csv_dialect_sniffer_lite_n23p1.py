import unittest

from repo_ready.csv_dialect_sniffer_lite_n23p1 import (
    DELIMITERS,
    Dialect,
    DialectError,
    detect_header,
    sniff,
    sniff_delimiter,
)


class TestSniffDelimiter(unittest.TestCase):
    def test_each_supported_delimiter(self) -> None:
        for delimiter in DELIMITERS:
            with self.subTest(delimiter=delimiter):
                sample = "\n".join(
                    delimiter.join(row) for row in (["id", "name", "age"], ["1", "ann", "30"])
                )
                self.assertEqual(sniff_delimiter(sample), delimiter)

    def test_quoted_commas_do_not_confuse_comma_detection(self) -> None:
        sample = 'name,note\n"Smith, J","a; b"\n"Doe, K","c; d"\n'
        self.assertEqual(sniff_delimiter(sample), ",")

    def test_commas_inside_unquoted_fields_with_semicolon_delimiter(self) -> None:
        sample = "name;desc\nbob;hi, there\nal;yo\n"
        self.assertEqual(sniff_delimiter(sample), ";")

    def test_consistency_beats_column_count(self) -> None:
        # Comma gives 3 columns on some rows only; pipe is consistent with 2.
        sample = "a|b,c\nd|e\nf|g\n"
        self.assertEqual(sniff_delimiter(sample), "|")

    def test_column_count_breaks_consistency_tie(self) -> None:
        sample = "a;b,c,d\ne;f,g,h\n"
        self.assertEqual(sniff_delimiter(sample), ",")

    def test_full_tie_uses_delimiter_order(self) -> None:
        sample = "a;b,c\nd;e,f\n"
        self.assertEqual(sniff_delimiter(sample), ",")
        sample = "a|b\tc\nd|e\tf\n"
        self.assertEqual(sniff_delimiter(sample), "\t")

    def test_blank_lines_and_crlf_are_ignored(self) -> None:
        sample = "\r\na|b\r\n\r\n1|2\r\n   \r\n3|4\r\n"
        self.assertEqual(sniff_delimiter(sample), "|")

    def test_single_row(self) -> None:
        self.assertEqual(sniff_delimiter("x\ty\tz"), "\t")

    def test_ragged_rows_still_detected(self) -> None:
        sample = "a;b;c\n1;2;3\n4;5\n6;7;8\n"
        self.assertEqual(sniff_delimiter(sample), ";")

    def test_deterministic_across_calls(self) -> None:
        sample = "a,b|c\n1,2|3\n"
        results = {sniff_delimiter(sample) for _ in range(20)}
        self.assertEqual(results, {","})

    def test_single_column_raises(self) -> None:
        with self.assertRaises(DialectError):
            sniff_delimiter("alpha\nbeta\ngamma\n")

    def test_unsupported_delimiter_only_raises(self) -> None:
        with self.assertRaises(DialectError):
            sniff_delimiter("a:b\nc:d\n")

    def test_empty_and_whitespace_raise(self) -> None:
        for sample in ("", "   ", "\n\n\t\n"):
            with self.subTest(sample=sample):
                with self.assertRaises(DialectError):
                    sniff_delimiter(sample)

    def test_non_string_raises_type_error(self) -> None:
        for sample in (None, b"a,b", 42, ["a,b"]):
            with self.subTest(sample=sample):
                with self.assertRaises(TypeError):
                    sniff_delimiter(sample)  # type: ignore[arg-type]

    def test_malformed_quotes_disqualify_candidate(self) -> None:
        # Text after a closing quote breaks strict comma parsing; pipe remains viable.
        sample = 'a|b,"c"d\n1|2,"3"4\n'
        self.assertEqual(sniff_delimiter(sample), "|")

    def test_dialect_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DialectError, ValueError))


class TestDetectHeader(unittest.TestCase):
    def test_text_header_over_numeric_columns(self) -> None:
        sample = "id,score\n1,2.5\n2,3.75\n3,-1e3\n"
        self.assertTrue(detect_header(sample, ","))

    def test_numeric_first_row_is_not_header(self) -> None:
        sample = "1,2.5\n2,3.75\n3,4\n"
        self.assertFalse(detect_header(sample, ","))

    def test_text_header_over_fixed_length_column(self) -> None:
        sample = "country\tcode\nFrance\tFR\nSpain\tES\n"
        self.assertTrue(detect_header(sample, "\t"))

    def test_all_text_rows_with_matching_lengths_is_not_header(self) -> None:
        sample = "ab;cd\nef;gh\nij;kl\n"
        self.assertFalse(detect_header(sample, ";"))

    def test_mixed_votes(self) -> None:
        # Numeric column votes for a header; fixed-length column votes against.
        sample = "id|xy\n1|ab\n2|cd\n"
        self.assertFalse(detect_header(sample, "|"))
        sample = "id|xy|total\n1|ab|10\n2|cd|20\n"
        self.assertTrue(detect_header(sample, "|"))

    def test_varying_text_lengths_abstain(self) -> None:
        sample = "name,city\nbob,paris\nalexandra,rome\n"
        self.assertFalse(detect_header(sample, ","))

    def test_empty_header_cell_is_not_header(self) -> None:
        sample = ",value\na,1\nb,2\n"
        self.assertFalse(detect_header(sample, ","))

    def test_single_row_is_not_header(self) -> None:
        self.assertFalse(detect_header("id,name\n", ","))

    def test_body_blank_cells_ignored(self) -> None:
        sample = "id,qty\n1,\n2,5\n,7\n"
        self.assertTrue(detect_header(sample, ","))

    def test_header_wider_than_body(self) -> None:
        sample = "id,qty,extra\n1,2\n3,4\n"
        self.assertTrue(detect_header(sample, ","))

    def test_unsupported_delimiter_raises(self) -> None:
        for delimiter in (":", "", ",,", None):
            with self.subTest(delimiter=delimiter):
                with self.assertRaises(DialectError):
                    detect_header("a,b\n1,2\n", delimiter)  # type: ignore[arg-type]

    def test_empty_sample_raises(self) -> None:
        with self.assertRaises(DialectError):
            detect_header("", ",")

    def test_non_string_sample_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            detect_header(b"a,b\n1,2", ",")  # type: ignore[arg-type]

    def test_malformed_sample_raises(self) -> None:
        with self.assertRaises(DialectError):
            detect_header('a,"b\n1,2', ",")


class TestSniff(unittest.TestCase):
    def test_csv_with_header(self) -> None:
        sample = "id,name,score\n1,ann,9.5\n2,bob,7\n"
        self.assertEqual(sniff(sample), Dialect(delimiter=",", has_header=True, column_count=3))

    def test_tsv_without_header(self) -> None:
        sample = "1\t2\n3\t4\n5\t6\n"
        self.assertEqual(sniff(sample), Dialect(delimiter="\t", has_header=False, column_count=2))

    def test_semicolon_european_decimals(self) -> None:
        sample = "item;price\napple;1,50\npear;2,25\n"
        result = sniff(sample)
        self.assertEqual(result.delimiter, ";")
        self.assertEqual(result.column_count, 2)
        self.assertTrue(result.has_header)

    def test_pipe_with_ragged_row_reports_modal_width(self) -> None:
        sample = "a|b|c\n1|2|3\n4|5\n6|7|8\n"
        self.assertEqual(sniff(sample), Dialect(delimiter="|", has_header=True, column_count=3))

    def test_result_is_frozen(self) -> None:
        result = sniff("a,b\n1,2\n")
        with self.assertRaises(AttributeError):
            result.delimiter = ";"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        sample = "x;y|z\n1;2|3\n4;5|6\n"
        self.assertEqual(len({sniff(sample) for _ in range(10)}), 1)

    def test_errors_propagate(self) -> None:
        with self.assertRaises(DialectError):
            sniff("only one column\nhere\n")
        with self.assertRaises(DialectError):
            sniff(" \n ")
        with self.assertRaises(TypeError):
            sniff(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

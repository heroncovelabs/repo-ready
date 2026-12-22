import dataclasses
import unittest

from repo_ready.csv_dialect_sniffer_lite import (
    CANDIDATE_DELIMITERS,
    DialectSniffResult,
    sniff_dialect,
)


class TestDelimiterDetection(unittest.TestCase):
    def test_comma_with_header(self) -> None:
        result = sniff_dialect("id,name,score\n1,alice,90\n2,bob,85\n")
        self.assertEqual(result.delimiter, ",")
        self.assertTrue(result.has_header)
        self.assertEqual(result.column_count, 3)
        self.assertEqual(result.row_count, 3)

    def test_tab_with_header(self) -> None:
        result = sniff_dialect("id\tscore\n1\t90\n2\t85\n")
        self.assertEqual(result.delimiter, "\t")
        self.assertTrue(result.has_header)
        self.assertEqual(result.column_count, 2)

    def test_semicolon_without_header(self) -> None:
        result = sniff_dialect("1;2;3\n4;5;6\n")
        self.assertEqual(result.delimiter, ";")
        self.assertFalse(result.has_header)
        self.assertEqual(result.column_count, 3)
        self.assertEqual(result.row_count, 2)

    def test_pipe_with_header(self) -> None:
        result = sniff_dialect("a|b|c\n1|2|3\n")
        self.assertEqual(result.delimiter, "|")
        self.assertTrue(result.has_header)
        self.assertEqual(result.column_count, 3)

    def test_quoted_fields_containing_comma(self) -> None:
        result = sniff_dialect('name,note\n"Smith, J","hello, world"\n')
        self.assertEqual(result.delimiter, ",")
        self.assertEqual(result.column_count, 2)
        self.assertEqual(result.row_count, 2)
        self.assertFalse(result.has_header)

    def test_quoted_fields_containing_semicolon_in_semicolon_file(self) -> None:
        result = sniff_dialect('a;b\n"x;y";z\n')
        self.assertEqual(result.delimiter, ";")
        self.assertEqual(result.column_count, 2)

    def test_crlf_line_endings(self) -> None:
        result = sniff_dialect("id,score\r\n1,90\r\n2,85\r\n")
        self.assertEqual(result.delimiter, ",")
        self.assertTrue(result.has_header)
        self.assertEqual(result.row_count, 3)

    def test_blank_lines_are_skipped(self) -> None:
        result = sniff_dialect("id,score\n\n1,90\n\n2,85\n\n")
        self.assertEqual(result.row_count, 3)
        self.assertTrue(result.has_header)

    def test_ragged_rows_use_modal_width(self) -> None:
        result = sniff_dialect("a,b,c\n1,2\n3,4,5\n")
        self.assertEqual(result.delimiter, ",")
        self.assertEqual(result.column_count, 3)
        self.assertEqual(result.row_count, 3)
        self.assertTrue(result.has_header)

    def test_consistency_beats_width(self) -> None:
        # Comma gives width 4 on one row only; semicolon is consistent at 2.
        result = sniff_dialect("a,b,c,d\n1;2\n3;4\n")
        self.assertEqual(result.delimiter, ";")
        self.assertEqual(result.column_count, 2)
        self.assertEqual(result.row_count, 3)

    def test_leading_and_trailing_whitespace_in_cells(self) -> None:
        result = sniff_dialect("  id , score \n 1 , 90 \n")
        self.assertEqual(result.delimiter, ",")
        self.assertTrue(result.has_header)


class TestTieBreaking(unittest.TestCase):
    def test_comma_beats_pipe_on_tie(self) -> None:
        self.assertEqual(sniff_dialect("a,b|c").delimiter, ",")

    def test_tab_beats_semicolon_on_tie(self) -> None:
        self.assertEqual(sniff_dialect("a;b\tc").delimiter, "\t")

    def test_semicolon_beats_pipe_on_tie(self) -> None:
        self.assertEqual(sniff_dialect("a|b;c").delimiter, ";")

    def test_candidate_order_is_fixed(self) -> None:
        self.assertEqual(CANDIDATE_DELIMITERS, (",", "\t", ";", "|"))


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_equal_results(self) -> None:
        sample = "id,name\n1,alice\n2,bob\n"
        first = sniff_dialect(sample)
        for _ in range(5):
            self.assertEqual(sniff_dialect(sample), first)

    def test_result_is_frozen(self) -> None:
        result = sniff_dialect("a,b\n1,2\n")
        self.assertIsInstance(result, DialectSniffResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.delimiter = ";"  # type: ignore[misc]


class TestHeaderDetection(unittest.TestCase):
    def test_all_numeric_rows_have_no_header(self) -> None:
        self.assertFalse(sniff_dialect("1,2\n3,4\n").has_header)

    def test_text_body_has_no_header(self) -> None:
        self.assertFalse(sniff_dialect("name,city\nalice,paris\nbob,rome\n").has_header)

    def test_single_row_has_no_header(self) -> None:
        result = sniff_dialect("id,name,score\n")
        self.assertFalse(result.has_header)
        self.assertEqual(result.row_count, 1)
        self.assertEqual(result.column_count, 3)

    def test_empty_body_cells_do_not_count_as_numeric(self) -> None:
        # Only column 0 votes (1 of 2), which is not a strict majority.
        self.assertFalse(sniff_dialect("id,score\n1,\n2,\n").has_header)

    def test_numeric_formats_are_recognised(self) -> None:
        result = sniff_dialect("a,b\n-1.5,+2e3\n.5,1.\n")
        self.assertTrue(result.has_header)

    def test_strict_majority_required(self) -> None:
        # Two of four columns vote: not a strict majority.
        self.assertFalse(sniff_dialect("a,b,1,2\n3,4,5,6\n").has_header)
        # Three of four columns vote.
        self.assertTrue(sniff_dialect("a,b,c,1\n3,4,5,6\n").has_header)

    def test_header_row_with_numeric_head_is_not_header(self) -> None:
        self.assertFalse(sniff_dialect("2020,2021\n1,2\n").has_header)


class TestInvalidInput(unittest.TestCase):
    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sniff_dialect(b"a,b\n1,2\n")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sniff_dialect(None)  # type: ignore[arg-type]

    def test_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sniff_dialect(123)  # type: ignore[arg-type]

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect("")

    def test_whitespace_only_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect("   \n\t\n")

    def test_no_delimiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect("hello world")

    def test_single_column_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect("hello\nworld\n")

    def test_only_blank_rows_after_parse_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect(",,\n;;\n")


if __name__ == "__main__":
    unittest.main()

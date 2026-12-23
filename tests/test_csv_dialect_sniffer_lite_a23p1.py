import unittest

from repo_ready.csv_dialect_sniffer_lite_a23p1 import (
    DELIMITERS,
    DialectSniffResult,
    sniff_dialect,
)


class TestDelimiterDetection(unittest.TestCase):
    def test_comma_with_header(self) -> None:
        result = sniff_dialect("a,b,c\n1,2,3\n4,5,6")
        self.assertEqual(result, DialectSniffResult(",", True, 3))

    def test_tab_with_header(self) -> None:
        result = sniff_dialect("a\tb\n1\t2")
        self.assertEqual(result, DialectSniffResult("\t", True, 2))

    def test_semicolon_without_header(self) -> None:
        result = sniff_dialect("1;2\n3;4")
        self.assertEqual(result, DialectSniffResult(";", False, 2))

    def test_pipe_with_text_body_has_no_header(self) -> None:
        result = sniff_dialect("a|b|c\nfoo|bar|baz")
        self.assertEqual(result, DialectSniffResult("|", False, 3))

    def test_pipe_with_header(self) -> None:
        result = sniff_dialect("id|name|score\n1|ann|9\n2|bob|7")
        self.assertEqual(result, DialectSniffResult("|", True, 3))

    def test_no_delimiter_found(self) -> None:
        result = sniff_dialect("hello world\nfoo bar")
        self.assertEqual(result, DialectSniffResult(None, False, 0))

    def test_single_column_text_is_not_delimited(self) -> None:
        result = sniff_dialect("alpha\nbeta\ngamma")
        self.assertEqual(result, DialectSniffResult(None, False, 0))

    def test_delimiters_constant_order(self) -> None:
        self.assertEqual(DELIMITERS, (",", "\t", ";", "|"))


class TestConsistencyAndTies(unittest.TestCase):
    def test_most_consistent_delimiter_beats_more_fields(self) -> None:
        # Tab gives 2 fields on every row; comma gives 1 and 3 fields.
        result = sniff_dialect("name\tnote\nann\ta,b,c")
        self.assertEqual(result, DialectSniffResult("\t", False, 2))

    def test_mode_width_used_for_column_count(self) -> None:
        # Comma: widths {3: 1, 2: 2}; the modal width 2 wins.
        result = sniff_dialect("a,b,c\n1,2\n3,4")
        self.assertEqual(result, DialectSniffResult(",", True, 2))

    def test_tie_prefers_earlier_delimiter(self) -> None:
        # Comma and semicolon both split half the rows into 2 fields.
        result = sniff_dialect("a,b\n1;2")
        self.assertEqual(result, DialectSniffResult(",", False, 2))

    def test_quoted_delimiter_does_not_count(self) -> None:
        result = sniff_dialect('name,note\n"a,b",1\n"c;d",2')
        self.assertEqual(result, DialectSniffResult(",", True, 2))


class TestHeaderDetection(unittest.TestCase):
    def test_numeric_first_row_is_not_header(self) -> None:
        result = sniff_dialect("1,2\nfoo,bar")
        self.assertEqual(result, DialectSniffResult(",", False, 2))

    def test_single_row_has_no_header(self) -> None:
        result = sniff_dialect("a,b,c")
        self.assertEqual(result, DialectSniffResult(",", False, 3))

    def test_text_column_below_header_is_not_header(self) -> None:
        result = sniff_dialect("name\tnote\nann\ta,b,c")
        self.assertFalse(result.has_header)

    def test_one_numeric_column_is_enough(self) -> None:
        result = sniff_dialect("name,age\nalice,3\nbob,4.5")
        self.assertEqual(result, DialectSniffResult(",", True, 2))

    def test_scientific_notation_counts_as_numeric(self) -> None:
        result = sniff_dialect("x,y\n1e3,2\n-4.,5")
        self.assertEqual(result, DialectSniffResult(",", True, 2))


class TestBlankRowsAndWhitespace(unittest.TestCase):
    def test_blank_rows_are_ignored(self) -> None:
        result = sniff_dialect("a,b\n\n1,2\n\n3,4\n")
        self.assertEqual(result, DialectSniffResult(",", True, 2))

    def test_surrounding_whitespace_is_kept_in_sample(self) -> None:
        result = sniff_dialect("\n  a;b\n  1;2\n")
        self.assertEqual(result, DialectSniffResult(";", True, 2))

    def test_repeated_calls_are_identical(self) -> None:
        sample = "id|name\n1|ann\n2|bob"
        self.assertEqual(sniff_dialect(sample), sniff_dialect(sample))


class TestErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for bad in (None, b"a,b\n1,2", 42, ["a", "b"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                sniff_dialect(bad)  # type: ignore[arg-type]

    def test_empty_sample_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect("")

    def test_whitespace_only_sample_rejected(self) -> None:
        for bad in ("   ", "\n\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sniff_dialect(bad)


if __name__ == "__main__":
    unittest.main()

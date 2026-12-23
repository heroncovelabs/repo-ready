import unittest

from repo_ready.csv_dialect_sniffer_lite_c23p1 import (
    DELIMITERS,
    DialectResult,
    sniff_dialect,
)


def _table(delimiter: str, rows: list[list[str]], newline: str = "\n") -> str:
    return "".join(delimiter.join(row) + newline for row in rows)


_PEOPLE = [["name", "age"], ["alice", "31"], ["bob", "45"]]


class TestDelimiterDetection(unittest.TestCase):
    def test_each_delimiter_with_header(self) -> None:
        for delimiter in DELIMITERS:
            with self.subTest(delimiter=delimiter):
                self.assertEqual(
                    sniff_dialect(_table(delimiter, _PEOPLE)),
                    DialectResult(delimiter, True, 2),
                )

    def test_each_delimiter_without_header(self) -> None:
        for delimiter in DELIMITERS:
            with self.subTest(delimiter=delimiter):
                self.assertEqual(
                    sniff_dialect(_table(delimiter, _PEOPLE[1:])),
                    DialectResult(delimiter, False, 2),
                )

    def test_line_ending_styles(self) -> None:
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                self.assertEqual(
                    sniff_dialect(_table(";", _PEOPLE, newline)),
                    DialectResult(";", True, 2),
                )

    def test_quoted_delimiters_and_newlines(self) -> None:
        sample = 'id,note\n1,"a; b; c"\n2, "x,\ny"\n3,"plain"\n'
        self.assertEqual(sniff_dialect(sample), DialectResult(",", True, 2))

    def test_decimal_commas_do_not_beat_semicolon(self) -> None:
        sample = "1,5;2,5\n3,1;4,2\n"
        self.assertEqual(sniff_dialect(sample), DialectResult(";", False, 2))

    def test_more_consistent_candidate_beats_priority(self) -> None:
        sample = "name,tags\nann,a;b\nben,c\ncat,d;e\n"
        self.assertEqual(sniff_dialect(sample).delimiter, ",")

    def test_ragged_row_is_tolerated(self) -> None:
        sample = "a|b|c\n1|2|3\n4|5\n6|7|8\n"
        self.assertEqual(sniff_dialect(sample), DialectResult("|", True, 3))

    def test_blank_lines_ignored(self) -> None:
        sample = "\nname,age\n\n   \nalice,31\n\n"
        self.assertEqual(sniff_dialect(sample), DialectResult(",", True, 2))

    def test_empty_tab_fields_are_kept(self) -> None:
        sample = "a\tb\tc\n\t\t\n1\t2\t3\n"
        self.assertEqual(sniff_dialect(sample).columns, 3)

    def test_undetectable_samples(self) -> None:
        samples = (
            "",
            "\n\n",
            "single\ncolumn\n",
            "Hello, world\nplain line\nanother line\n",
            "a,b\nplain\n",
        )
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(sniff_dialect(sample), DialectResult(None, False, 0))

    def test_oversized_field_does_not_raise(self) -> None:
        self.assertIsNone(sniff_dialect("x" * 200_000).delimiter)


class TestHeaderDetection(unittest.TestCase):
    def test_single_row_has_no_header(self) -> None:
        self.assertEqual(sniff_dialect("name,age\n"), DialectResult(",", False, 2))

    def test_bom_is_ignored(self) -> None:
        sample = "\ufeffid,x\n1,a\n2,b\n"
        self.assertTrue(sniff_dialect(sample).has_header)

    def test_typed_columns(self) -> None:
        for value in ("-1.5e3", "$1,200.50", "40%", "2024-01-31", "false"):
            with self.subTest(value=value):
                typed = f"thing\tmeasure\nfoo\t{value}\nbarbaz\t{value}\n"
                self.assertTrue(sniff_dialect(typed).has_header)

    def test_missing_values_do_not_hide_column_type(self) -> None:
        sample = "thing|measure\nfoo|1\nbarbaz|NA\nqux|\n"
        self.assertTrue(sniff_dialect(sample).has_header)

    def test_text_table_with_common_names(self) -> None:
        sample = "name,city\nalice,paris\nbob,rome\n"
        self.assertTrue(sniff_dialect(sample).has_header)

    def test_fixed_width_codes(self) -> None:
        sample = "region,market\nUS,NY\nFR,PA\n"
        self.assertTrue(sniff_dialect(sample).has_header)

    def test_headerless_text(self) -> None:
        sample = "alice,paris\nbob,rome\ncarol,oslo\n"
        self.assertFalse(sniff_dialect(sample).has_header)

    def test_value_repeated_below_counts_against_header(self) -> None:
        sample = "red,big\nred,small\nblue,big\n"
        self.assertFalse(sniff_dialect(sample).has_header)

    def test_disqualified_first_rows(self) -> None:
        for first in ("name,2024", "name,2024-01-01", "name,true", "id,ID", "id,"):
            with self.subTest(first=first):
                sample = f"{first}\nbob,1\nann,2\n"
                self.assertFalse(sniff_dialect(sample).has_header)

    def test_blank_index_column_name_is_allowed(self) -> None:
        sample = ",score\n0,9\n1,7\n"
        self.assertTrue(sniff_dialect(sample).has_header)


class TestContract(unittest.TestCase):
    def test_repeated_calls_agree(self) -> None:
        sample = _table("|", _PEOPLE)
        self.assertEqual(sniff_dialect(sample), sniff_dialect(sample))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sniff_dialect(b"a,b\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

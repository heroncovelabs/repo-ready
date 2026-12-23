import unittest

from repo_ready.csv_dialect_sniffer_lite_m23p1 import (
    Dialect,
    sniff,
    sniff_delimiter,
    sniff_header,
)


class TestDelimiter(unittest.TestCase):
    def test_each_delimiter(self) -> None:
        for d in ",\t;|":
            s = d.join(["a", "b", "c"]) + "\n" + d.join(["1", "2", "3"]) + "\n"
            self.assertEqual(sniff_delimiter(s), d)

    def test_quoted_delimiter_ignored(self) -> None:
        s = '"a,b,c";"d"\n"1";"2,3"\n'
        self.assertEqual(sniff_delimiter(s), ";")

    def test_crlf(self) -> None:
        self.assertEqual(sniff_delimiter("a|b\r\n1|2\r\n"), "|")

    def test_tie_prefers_comma(self) -> None:
        self.assertEqual(sniff_delimiter("a,b;c\n"), ",")

    def test_restricted_candidates(self) -> None:
        self.assertEqual(sniff_delimiter("a,b;c\n", ";"), ";")

    def test_consistency_wins(self) -> None:
        s = "a,b,c\n1,2,3\n4,5,6\n"
        self.assertEqual(sniff_delimiter(s + "x;y\n"), ",")

    def test_deterministic(self) -> None:
        s = "a;b\n1;2\n"
        self.assertEqual(sniff_delimiter(s), sniff_delimiter(s))

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            sniff_delimiter(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sniff_delimiter("  \n")
        with self.assertRaises(ValueError):
            sniff_delimiter("single\ncolumn\n")
        with self.assertRaises(ValueError):
            sniff_delimiter("a,b", "")
        with self.assertRaises(ValueError):
            sniff_delimiter("a,b", ":")
        with self.assertRaises(ValueError):
            sniff_delimiter("a,b", ",,")
        with self.assertRaises(TypeError):
            sniff_delimiter("a,b", 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sniff_delimiter("a,b", max_rows=0)
        with self.assertRaises(TypeError):
            sniff_delimiter("a,b", max_rows=True)  # type: ignore[arg-type]


class TestHeader(unittest.TestCase):
    def test_header_present(self) -> None:
        self.assertTrue(sniff_header("name,age\nbob,3\nann,4\n", ","))

    def test_no_header_numeric(self) -> None:
        self.assertFalse(sniff_header("1,2\n3,4\n", ","))

    def test_text_only_ambiguous(self) -> None:
        self.assertFalse(sniff_header("a,b\nc,d\n", ","))

    def test_single_row(self) -> None:
        self.assertFalse(sniff_header("a,b\n", ","))

    def test_ragged_body_ignored(self) -> None:
        self.assertFalse(sniff_header("a,b\n1\n", ","))

    def test_float_column(self) -> None:
        self.assertTrue(sniff_header("x|y\n1.5|a\n2e3|b\n", "|"))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            sniff_header("a,b\n1,2", ":")
        with self.assertRaises(TypeError):
            sniff_header("a,b\n1,2", None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sniff_header("", ",")


class TestSniff(unittest.TestCase):
    def test_full(self) -> None:
        self.assertEqual(
            sniff("id\tname\n1\tx\n2\ty\n"), Dialect("\t", True, 2)
        )

    def test_no_header(self) -> None:
        self.assertEqual(sniff("1;2;3\n4;5;6\n"), Dialect(";", False, 3))

    def test_sequence_delimiters(self) -> None:
        self.assertEqual(sniff("a,b;c\n", [";"]).delimiter, ";")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            sniff("nothing")


if __name__ == "__main__":
    unittest.main()

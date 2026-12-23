import unittest

from repo_ready.csv_dialect_sniffer_lite_a23p1_d23m2_147 import (
    SniffResult,
    detect_delimiter,
    detect_header,
    sniff,
)


class TestDelimiter(unittest.TestCase):
    def test_each_delimiter(self) -> None:
        for d in (",", "\t", ";", "|"):
            s = d.join(["a", "b", "c"]) + "\n" + d.join(["1", "2", "3"]) + "\n"
            self.assertEqual(detect_delimiter(s), d)

    def test_quoted_delimiter_ignored(self) -> None:
        s = 'a;b\n"x,y,z";2\n"p,q,r";3\n'
        self.assertEqual(detect_delimiter(s), ";")

    def test_tie_prefers_comma(self) -> None:
        self.assertEqual(detect_delimiter("a,b;c\n"), ",")

    def test_crlf_and_blank_lines(self) -> None:
        self.assertEqual(detect_delimiter("a|b\r\n\r\n1|2\r\n"), "|")

    def test_deterministic(self) -> None:
        s = "a,b\n1,2\n"
        self.assertEqual(sniff(s), sniff(s))

    def test_errors(self) -> None:
        for bad in ("", "  \n\n", "single\ncolumn\n"):
            with self.assertRaises(ValueError):
                detect_delimiter(bad)
        with self.assertRaises(TypeError):
            detect_delimiter(None)  # type: ignore[arg-type]


class TestHeader(unittest.TestCase):
    def test_header_numeric_columns(self) -> None:
        self.assertTrue(detect_header("id,age\n1,30\n2,40\n", ","))

    def test_no_header_numeric(self) -> None:
        self.assertFalse(detect_header("1,2\n3,4\n", ","))

    def test_text_unique_header(self) -> None:
        self.assertTrue(detect_header("name,city\nann,paris\n", ","))

    def test_text_duplicate_first_row(self) -> None:
        self.assertFalse(detect_header("x,x\nann,paris\n", ","))

    def test_single_row(self) -> None:
        self.assertFalse(detect_header("a,b\n", ","))

    def test_numeric_label_vs_data(self) -> None:
        self.assertFalse(detect_header("1,x\n2,y\n3,z\n", ","))

    def test_bad_delimiter(self) -> None:
        with self.assertRaises(ValueError):
            detect_header("a:b\n1:2\n", ":")
        with self.assertRaises(ValueError):
            detect_header("", ",")


class TestSniff(unittest.TestCase):
    def test_sniff(self) -> None:
        self.assertEqual(sniff("id|name\n1|a\n2|b\n"), SniffResult("|", True))
        self.assertEqual(sniff("1\t2\n3\t4\n"), SniffResult("\t", False))


if __name__ == "__main__":
    unittest.main()

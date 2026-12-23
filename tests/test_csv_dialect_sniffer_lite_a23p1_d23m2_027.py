import unittest

from repo_ready.csv_dialect_sniffer_lite_a23p1_d23m2_027 import (
    detect_delimiter,
    detect_header,
    sniff,
)


class TestSniffer(unittest.TestCase):
    def test_each_delimiter(self) -> None:
        for d in [",", "\t", ";", "|"]:
            s = d.join(["name", "age"]) + "\n" + d.join(["bob", "30"]) + "\n" + d.join(["amy", "25"])
            self.assertEqual(detect_delimiter(s), d)
            r = sniff(s)
            self.assertEqual((r.delimiter, r.has_header, r.columns, r.rows), (d, True, 2, 3))

    def test_quoted_delimiter(self) -> None:
        s = 'a;b\n"x,y,z";1\n"p,q";2\n'
        self.assertEqual(detect_delimiter(s), ";")

    def test_no_header(self) -> None:
        self.assertFalse(sniff("1,2\n3,4\n").has_header)
        self.assertFalse(sniff("a,b\nc,d\n").has_header)

    def test_duplicate_or_empty_header(self) -> None:
        self.assertFalse(detect_header("a,a\nx,1\n", ","))
        self.assertFalse(detect_header("a,\nx,1\n", ","))

    def test_single_row(self) -> None:
        self.assertFalse(detect_header("a,b\n", ","))

    def test_deterministic(self) -> None:
        s = "a,b\n1,2\n"
        self.assertEqual(sniff(s), sniff(s))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            detect_delimiter("")
        with self.assertRaises(ValueError):
            detect_delimiter("   \n")
        with self.assertRaises(ValueError):
            detect_delimiter("abc\ndef\n")
        with self.assertRaises(TypeError):
            detect_delimiter(b"a,b")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            detect_header("a,b\n1,2", ":")


if __name__ == "__main__":
    unittest.main()

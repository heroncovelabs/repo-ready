import unittest

from repo_ready.ini_comment_preserving_parser_a23p1_d23m2_040 import (
    IniParseError,
    IniRecord,
    parse_ini,
)


class TestParseIni(unittest.TestCase):
    def test_basic_with_line_numbers(self) -> None:
        text = "# c\n[a]\nx = 1\n\n; c2\ny=2\n[b]\nx = 3\n"
        self.assertEqual(
            parse_ini(text),
            (
                IniRecord("a", "x", "1", 3),
                IniRecord("a", "y", "2", 6),
                IniRecord("b", "x", "3", 8),
            ),
        )

    def test_global_section_and_empty_value(self) -> None:
        self.assertEqual(parse_ini("k=\n"), (IniRecord("", "k", "", 1),))

    def test_value_keeps_equals(self) -> None:
        self.assertEqual(parse_ini("[s]\nk = a=b\n")[0].value, "a=b")

    def test_empty_and_comment_only(self) -> None:
        self.assertEqual(parse_ini(""), ())
        self.assertEqual(parse_ini("# a\n; b\n\n"), ())

    def test_crlf(self) -> None:
        self.assertEqual(parse_ini("[s]\r\nk=v\r\n")[0].line, 2)

    def test_deterministic(self) -> None:
        t = "[s]\na=1\nb=2\n"
        self.assertEqual(parse_ini(t), parse_ini(t))

    def test_duplicate_key_same_section(self) -> None:
        with self.assertRaisesRegex(IniParseError, "line 3"):
            parse_ini("[s]\na=1\na=2\n")

    def test_duplicate_key_repeated_header(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s]\na=1\n[t]\n[s]\na=2\n")

    def test_duplicate_global_key(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("a=1\na=2\n")

    def test_same_key_different_sections_ok(self) -> None:
        self.assertEqual(len(parse_ini("[s]\na=1\n[t]\na=2\n")), 2)

    def test_malformed(self) -> None:
        for bad in ("[s\n", "[]\n", "[a[b]\n", "novalue\n", "=v\n", " = v\n"):
            with self.subTest(bad=bad), self.assertRaises(IniParseError):
                parse_ini(bad)

    def test_non_str(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.dotenv_strict_parser_a23p1 import (
    DotenvError,
    parse_dotenv,
    parse_dotenv_file,
)


class TestParse(unittest.TestCase):
    def test_basic_and_empty(self) -> None:
        self.assertEqual(parse_dotenv(""), {})
        self.assertEqual(parse_dotenv("A=1\nB=\n"), {"A": "1", "B": ""})

    def test_comments_and_blank(self) -> None:
        text = "# c\n\nA=1 # inline\nB=x#y\n  # indented\n"
        self.assertEqual(parse_dotenv(text), {"A": "1", "B": "x#y"})

    def test_export_and_spaces(self) -> None:
        self.assertEqual(parse_dotenv("export A = hi there "), {"A": "hi there"})

    def test_single_quotes_literal(self) -> None:
        self.assertEqual(parse_dotenv(r"A='a\nb # c'  # t"), {"A": r"a\nb # c"})

    def test_double_quotes_escapes(self) -> None:
        self.assertEqual(
            parse_dotenv('A="a\\nb\\t\\"q\\"\\\\ # x" # t'),
            {"A": 'a\nb\t"q"\\ # x'},
        )

    def test_bom_and_crlf(self) -> None:
        self.assertEqual(parse_dotenv("\ufeffA=1\r\nB=2\r\n"), {"A": "1", "B": "2"})

    def test_equals_in_value(self) -> None:
        self.assertEqual(parse_dotenv("A=b=c"), {"A": "b=c"})

    def test_order_deterministic(self) -> None:
        self.assertEqual(list(parse_dotenv("B=1\nA=2")), ["B", "A"])

    def test_no_environ_mutation(self) -> None:
        before = dict(os.environ)
        parse_dotenv("ZZ_DOTENV_A23P1=1")
        self.assertEqual(dict(os.environ), before)


class TestErrors(unittest.TestCase):
    def assert_bad(self, text: str) -> None:
        with self.assertRaises(DotenvError):
            parse_dotenv(text)

    def test_duplicate(self) -> None:
        self.assert_bad("A=1\nA=2")
        self.assert_bad("A=1\nexport A='2'")

    def test_missing_equals(self) -> None:
        self.assert_bad("JUSTKEY")

    def test_bad_keys(self) -> None:
        self.assert_bad("=v")
        self.assert_bad("1A=v")
        self.assert_bad("A-B=v")
        self.assert_bad("A B=v")

    def test_unterminated(self) -> None:
        self.assert_bad("A='x")
        self.assert_bad('A="x')
        self.assert_bad('A="x\\"')

    def test_bad_escape(self) -> None:
        self.assert_bad('A="\\q"')
        self.assert_bad('A="x\\')

    def test_trailing_junk(self) -> None:
        self.assert_bad("A='x' y")
        self.assert_bad('A="x"y')

    def test_error_has_line(self) -> None:
        with self.assertRaisesRegex(DotenvError, "line 2"):
            parse_dotenv("A=1\nbad")

    def test_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_dotenv(b"A=1")  # type: ignore[arg-type]


class TestFile(unittest.TestCase):
    def test_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("A=1\n", encoding="utf-8")
            self.assertEqual(parse_dotenv_file(p), {"A": "1"})
            self.assertEqual(parse_dotenv_file(str(p)), {"A": "1"})
            p.write_bytes(b"A=\xff\n")
            with self.assertRaises(DotenvError):
                parse_dotenv_file(p)
            with self.assertRaises(FileNotFoundError):
                parse_dotenv_file(Path(d) / "missing")


if __name__ == "__main__":
    unittest.main()

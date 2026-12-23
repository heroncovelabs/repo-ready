import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.dotenv_strict_parser_a23p1_d23m2_071 import (
    DotenvError,
    parse_dotenv,
    parse_dotenv_file,
)


class TestParse(unittest.TestCase):
    def test_basic_and_order(self) -> None:
        self.assertEqual(list(parse_dotenv("B=2\nA=1\n").items()), [("B", "2"), ("A", "1")])

    def test_empty_and_comments(self) -> None:
        self.assertEqual(parse_dotenv(""), {})
        self.assertEqual(parse_dotenv("# c\n\n   \n  # d\nA=\nB=  \n"), {"A": "", "B": ""})

    def test_inline_comment(self) -> None:
        self.assertEqual(parse_dotenv("A=1 # note\nB=x#y\nC=# only"), {"A": "1", "B": "x#y", "C": ""})

    def test_single_quotes(self) -> None:
        self.assertEqual(parse_dotenv("A='a # b \\n $X' # c"), {"A": "a # b \\n $X"})

    def test_double_quotes(self) -> None:
        got = parse_dotenv('A="a\\nb\\t\\"q\\" \\\\ # x"  # c')
        self.assertEqual(got, {"A": 'a\nb\t"q" \\ # x'})

    def test_export_and_spaces(self) -> None:
        self.assertEqual(parse_dotenv("export A = 1\n  B=2"), {"A": "1", "B": "2"})

    def test_export_prefix_key_not_stripped(self) -> None:
        self.assertEqual(parse_dotenv("exported=1"), {"exported": "1"})

    def test_crlf(self) -> None:
        self.assertEqual(parse_dotenv("A=1\r\nB='2'\r\n"), {"A": "1", "B": "2"})

    def test_value_with_equals(self) -> None:
        self.assertEqual(parse_dotenv("A=b=c"), {"A": "b=c"})

    def test_no_environ_mutation(self) -> None:
        before = dict(os.environ)
        parse_dotenv("ZZ_DOTENV_TEST_KEY=1")
        self.assertEqual(dict(os.environ), before)
        self.assertNotIn("ZZ_DOTENV_TEST_KEY", os.environ)


class TestErrors(unittest.TestCase):
    def assert_bad(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(DotenvError) as cm:
            parse_dotenv(text)
        self.assertIn(fragment, str(cm.exception))

    def test_duplicate(self) -> None:
        self.assert_bad("A=1\nB=2\nA=3", "line 3: duplicate key")

    def test_duplicate_with_export(self) -> None:
        self.assert_bad("A=1\nexport A=2", "duplicate")

    def test_missing_equals(self) -> None:
        self.assert_bad("A", "missing '='")

    def test_invalid_keys(self) -> None:
        for text in ("=1", "1A=1", "A-B=1", "A B=1", "export =1"):
            self.assert_bad(text, "invalid key")

    def test_unterminated(self) -> None:
        self.assert_bad("A='x", "unterminated")
        self.assert_bad('A="x', "unterminated")
        self.assert_bad('A="x\\"', "unterminated")

    def test_trailing_garbage(self) -> None:
        self.assert_bad("A='x' y", "after closing quote")
        self.assert_bad('A="x"y', "after closing quote")

    def test_bad_escape(self) -> None:
        self.assert_bad('A="\\q"', "invalid escape")

    def test_quote_in_unquoted(self) -> None:
        self.assert_bad("A=ab'c", "quote")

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

    def test_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(DotenvError):
                parse_dotenv_file(Path(d) / "nope")

    def test_bad_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_bytes(b"A=\xff\n")
            with self.assertRaises(DotenvError):
                parse_dotenv_file(p)


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.dotenv_strict_parser_c23p1 import (
    DotenvParseError,
    load_dotenv_file,
    parse_dotenv,
)


class TestParseDotenvHappyPaths(unittest.TestCase):
    def test_simple_assignments(self) -> None:
        self.assertEqual(parse_dotenv("A=1\nB=two\n"), {"A": "1", "B": "two"})

    def test_empty_text(self) -> None:
        self.assertEqual(parse_dotenv(""), {})

    def test_preserves_insertion_order(self) -> None:
        result = parse_dotenv("ZED=1\nALPHA=2\nMID=3")
        self.assertEqual(list(result), ["ZED", "ALPHA", "MID"])

    def test_blank_and_comment_lines_ignored(self) -> None:
        text = "\n# heading\n   \n  # indented comment\nA=1\n\n"
        self.assertEqual(parse_dotenv(text), {"A": "1"})

    def test_export_prefix(self) -> None:
        self.assertEqual(parse_dotenv("export A=1\nexport\tB=2"), {"A": "1", "B": "2"})

    def test_key_named_export(self) -> None:
        self.assertEqual(parse_dotenv("export=1"), {"export": "1"})

    def test_whitespace_around_equals_and_value(self) -> None:
        self.assertEqual(parse_dotenv("  A  =   spaced value   "), {"A": "spaced value"})

    def test_empty_values(self) -> None:
        self.assertEqual(
            parse_dotenv("A=\nB=''\nC=\"\"\nD=   "),
            {"A": "", "B": "", "C": "", "D": ""},
        )

    def test_unquoted_inline_comment(self) -> None:
        self.assertEqual(parse_dotenv("A=value # note"), {"A": "value"})

    def test_unquoted_hash_without_space_is_literal(self) -> None:
        self.assertEqual(parse_dotenv("A=abc#def\nB=#hex"), {"A": "abc#def", "B": "#hex"})

    def test_unquoted_value_that_is_only_comment(self) -> None:
        self.assertEqual(parse_dotenv("A= # nothing here"), {"A": ""})

    def test_unquoted_value_keeps_equals_signs(self) -> None:
        self.assertEqual(parse_dotenv("URL=a=b=c"), {"URL": "a=b=c"})

    def test_single_quoted_is_literal(self) -> None:
        text = "A='  raw \\n $HOME # not a comment  '"
        self.assertEqual(parse_dotenv(text), {"A": "  raw \\n $HOME # not a comment  "})

    def test_single_quoted_may_contain_double_quote(self) -> None:
        self.assertEqual(parse_dotenv("A='say \"hi\"'"), {"A": 'say "hi"'})

    def test_double_quoted_preserves_spaces_and_hash(self) -> None:
        self.assertEqual(parse_dotenv('A="  x # y  "'), {"A": "  x # y  "})

    def test_double_quoted_escapes(self) -> None:
        text = 'A="l1\\nl2\\tt\\rr\\\\b\\"q\\$v"'
        self.assertEqual(parse_dotenv(text), {"A": 'l1\nl2\tt\rr\\b"q$v'})

    def test_double_quoted_may_contain_single_quote(self) -> None:
        self.assertEqual(parse_dotenv('A="it\'s"'), {"A": "it's"})

    def test_comment_after_closing_quote(self) -> None:
        self.assertEqual(
            parse_dotenv("A='x' # c\nB=\"y\"   #c\nC='z'#tight\nD=\"w\"   "),
            {"A": "x", "B": "y", "C": "z", "D": "w"},
        )

    def test_whitespace_before_opening_quote(self) -> None:
        self.assertEqual(parse_dotenv("A=   'x'"), {"A": "x"})

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_dotenv("A=1\r\nB='2'\r\n"), {"A": "1", "B": "2"})

    def test_leading_bom_is_ignored(self) -> None:
        self.assertEqual(parse_dotenv("\N{ZERO WIDTH NO-BREAK SPACE}A=1"), {"A": "1"})

    def test_unicode_values(self) -> None:
        self.assertEqual(parse_dotenv("A=héllo\nB=\"日本\""), {"A": "héllo", "B": "日本"})

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(parse_dotenv("a=1\nA=2"), {"a": "1", "A": "2"})

    def test_deterministic_output(self) -> None:
        text = "B=2\nA='1'\nC=\"3\""
        self.assertEqual(parse_dotenv(text), parse_dotenv(text))
        self.assertEqual(list(parse_dotenv(text).items()), [("B", "2"), ("A", "1"), ("C", "3")])

    def test_does_not_mutate_os_environ(self) -> None:
        key = "REPO_READY_DOTENV_TEST_KEY"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(key, None)
            before = dict(os.environ)
            result = parse_dotenv(f"{key}=hunter2")
            self.assertEqual(result, {key: "hunter2"})
            self.assertEqual(dict(os.environ), before)
            self.assertNotIn(key, os.environ)

    def test_does_not_expand_variables(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": "/home/x"}):
            self.assertEqual(parse_dotenv('A=$HOME\nB="${HOME}"'), {"A": "$HOME", "B": "${HOME}"})


class TestParseDotenvErrors(unittest.TestCase):
    def assert_parse_error(self, text: str, line_number: int, fragment: str) -> None:
        with self.assertRaises(DotenvParseError) as ctx:
            parse_dotenv(text)
        self.assertEqual(ctx.exception.line_number, line_number)
        self.assertIn(fragment, str(ctx.exception))
        self.assertTrue(str(ctx.exception).startswith(f"line {line_number}: "))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DotenvParseError, ValueError))

    def test_non_string_input(self) -> None:
        for bad in (b"A=1", None, 1, ["A=1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_dotenv(bad)  # type: ignore[arg-type]

    def test_duplicate_key(self) -> None:
        self.assert_parse_error("A=1\nB=2\nA=3", 3, "duplicate key 'A' (first defined on line 1)")

    def test_duplicate_key_with_export_prefix(self) -> None:
        self.assert_parse_error("A=1\nexport A=1", 2, "duplicate key 'A'")

    def test_duplicate_key_with_empty_values(self) -> None:
        self.assert_parse_error("A=\n\n# c\nA=''", 4, "duplicate key 'A'")

    def test_missing_equals(self) -> None:
        self.assert_parse_error("A=1\nJUSTAKEY", 2, "expected KEY=value")

    def test_missing_key(self) -> None:
        self.assert_parse_error("=value", 1, "expected KEY=value")

    def test_invalid_keys(self) -> None:
        for line in ("1A=x", "A-B=x", "A.B=x", "A B=x", "export 1A=x", "export"):
            with self.subTest(line=line):
                self.assert_parse_error(line, 1, "expected KEY=value")

    def test_unterminated_single_quote(self) -> None:
        self.assert_parse_error("A='open", 1, "unterminated single-quoted value")

    def test_unterminated_double_quote(self) -> None:
        self.assert_parse_error('A="open', 1, "unterminated double-quoted value")

    def test_double_quote_ending_in_escaped_quote(self) -> None:
        self.assert_parse_error('A="open\\"', 1, "unterminated double-quoted value")

    def test_double_quote_ending_in_backslash(self) -> None:
        self.assert_parse_error('A="open\\', 1, "unterminated double-quoted value")

    def test_multiline_quotes_rejected(self) -> None:
        self.assert_parse_error('A="first\nsecond"', 1, "unterminated double-quoted value")

    def test_unknown_escape(self) -> None:
        self.assert_parse_error('A="bad\\q"', 1, "unknown escape sequence '\\q'")

    def test_trailing_garbage_after_single_quote(self) -> None:
        self.assert_parse_error("A='x' y", 1, "unexpected characters after closing quote")

    def test_trailing_garbage_after_double_quote(self) -> None:
        self.assert_parse_error('A="x"y', 1, "unexpected characters after closing quote")

    def test_error_line_number_counts_blank_and_comment_lines(self) -> None:
        self.assert_parse_error("# c\n\nA=1\n\nbroken", 5, "expected KEY=value")

    def test_error_line_number_with_crlf(self) -> None:
        self.assert_parse_error("A=1\r\nB='x\r\n", 2, "unterminated single-quoted value")


class TestLoadDotenvFile(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_loads_path(self) -> None:
        path = self.root / ".env"
        path.write_text("# config\nA=1\nB='two'\n", encoding="utf-8")
        self.assertEqual(load_dotenv_file(path), {"A": "1", "B": "two"})

    def test_accepts_str_path(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1", encoding="utf-8")
        self.assertEqual(load_dotenv_file(str(path)), {"A": "1"})

    def test_custom_encoding(self) -> None:
        path = self.root / ".env"
        path.write_bytes("A=café".encode("latin-1"))
        self.assertEqual(load_dotenv_file(path, encoding="latin-1"), {"A": "café"})

    def test_propagates_parse_error(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1\nA=2", encoding="utf-8")
        with self.assertRaises(DotenvParseError) as ctx:
            load_dotenv_file(path)
        self.assertEqual(ctx.exception.line_number, 2)

    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dotenv_file(self.root / "missing.env")

    def test_invalid_path_type(self) -> None:
        with self.assertRaises(TypeError):
            load_dotenv_file(42)  # type: ignore[arg-type]

    def test_does_not_mutate_os_environ(self) -> None:
        key = "REPO_READY_DOTENV_FILE_KEY"
        path = self.root / ".env"
        path.write_text(f"{key}=hunter2", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(key, None)
            before = dict(os.environ)
            self.assertEqual(load_dotenv_file(path), {key: "hunter2"})
            self.assertEqual(dict(os.environ), before)


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.dotenv_strict_parser import DotenvError, load_dotenv_file, parse_dotenv, with_dotenv_values


class TestParseDotenvHappyPaths(unittest.TestCase):
    def test_simple_assignments_keep_file_order(self) -> None:
        self.assertEqual(parse_dotenv("B=2\nA=1\n"), {"B": "2", "A": "1"})

    def test_empty_text_yields_empty_mapping(self) -> None:
        self.assertEqual(parse_dotenv(""), {})

    def test_only_blank_and_comment_lines_yield_empty_mapping(self) -> None:
        self.assertEqual(parse_dotenv("\n   \n# one\n   # indented comment\n"), {})

    def test_export_prefix_and_whitespace_around_equals(self) -> None:
        self.assertEqual(parse_dotenv("export HOST = localhost\n  PORT=8080  \n"), {"HOST": "localhost", "PORT": "8080"})

    def test_key_named_export_without_prefix_meaning(self) -> None:
        self.assertEqual(parse_dotenv("export=1\n"), {"export": "1"})

    def test_underscore_leading_and_digits_in_key(self) -> None:
        self.assertEqual(parse_dotenv("_PRIVATE_2=x\n"), {"_PRIVATE_2": "x"})

    def test_empty_values(self) -> None:
        self.assertEqual(parse_dotenv("EMPTY=\nQUOTED=\"\"\nSINGLE=''\n"), {"EMPTY": "", "QUOTED": "", "SINGLE": ""})

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_dotenv("A=1\r\nB=2\r\n"), {"A": "1", "B": "2"})

    def test_value_with_equals_sign_is_kept(self) -> None:
        self.assertEqual(parse_dotenv("URL=https://x/?a=b\n"), {"URL": "https://x/?a=b"})

    def test_unquoted_inline_comment_is_dropped(self) -> None:
        self.assertEqual(parse_dotenv("URL=http://x/#frag # the url\n"), {"URL": "http://x/#frag"})

    def test_unquoted_value_starting_with_hash_is_empty(self) -> None:
        self.assertEqual(parse_dotenv("A=#not a value\n"), {"A": ""})

    def test_hash_without_preceding_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_dotenv("COLOR=ff#00aa\n"), {"COLOR": "ff#00aa"})

    def test_interior_quote_in_unquoted_value_is_literal(self) -> None:
        self.assertEqual(parse_dotenv("MSG=it's fine\n"), {"MSG": "it's fine"})


class TestSingleQuotedValues(unittest.TestCase):
    def test_single_quotes_are_unwrapped(self) -> None:
        self.assertEqual(parse_dotenv("B='single value'\n"), {"B": "single value"})

    def test_single_quotes_keep_hash_and_spaces(self) -> None:
        self.assertEqual(parse_dotenv("A=' # not a comment '\n"), {"A": " # not a comment "})

    def test_single_quotes_take_backslashes_literally(self) -> None:
        self.assertEqual(parse_dotenv(r"PATH_LIKE='C:\new\table'" + "\n"), {"PATH_LIKE": r"C:\new\table"})

    def test_double_quote_inside_single_quotes_is_literal(self) -> None:
        self.assertEqual(parse_dotenv("A='say \"hi\"'\n"), {"A": 'say "hi"'})

    def test_trailing_comment_after_closing_quote_is_allowed(self) -> None:
        self.assertEqual(parse_dotenv("A='x'   # note\n"), {"A": "x"})

    def test_trailing_whitespace_after_closing_quote_is_allowed(self) -> None:
        self.assertEqual(parse_dotenv("A='x'   \n"), {"A": "x"})


class TestDoubleQuotedValues(unittest.TestCase):
    def test_double_quotes_keep_hash_and_spaces(self) -> None:
        self.assertEqual(parse_dotenv('A="hello # world"\n'), {"A": "hello # world"})

    def test_escape_sequences_are_decoded(self) -> None:
        self.assertEqual(parse_dotenv(r'A="line1\nline2\ttab\rcr\\slash\"quote"' + "\n"), {"A": 'line1\nline2\ttab\rcr\\slash"quote'})

    def test_single_quote_inside_double_quotes_is_literal(self) -> None:
        self.assertEqual(parse_dotenv("A=\"it's\"\n"), {"A": "it's"})

    def test_trailing_comment_after_closing_quote_is_allowed(self) -> None:
        self.assertEqual(parse_dotenv('A="x" # note\n'), {"A": "x"})

    def test_unknown_escape_is_rejected(self) -> None:
        with self.assertRaises(DotenvError) as ctx:
            parse_dotenv(r'A="bad\x"' + "\n")
        self.assertEqual(ctx.exception.line, 1)
        self.assertIn("invalid escape", str(ctx.exception))

    def test_dangling_backslash_before_end_is_unterminated(self) -> None:
        with self.assertRaisesRegex(DotenvError, "unterminated double-quoted"):
            parse_dotenv('A="abc\\"\n')


class TestErrorPaths(unittest.TestCase):
    def test_unterminated_single_quote(self) -> None:
        with self.assertRaisesRegex(DotenvError, "unterminated single-quoted"):
            parse_dotenv("A='open\n")

    def test_unterminated_double_quote(self) -> None:
        with self.assertRaisesRegex(DotenvError, "unterminated double-quoted"):
            parse_dotenv('A="open\n')

    def test_text_after_closing_single_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(DotenvError, "unexpected text after closing quote"):
            parse_dotenv("A='x'y\n")

    def test_text_after_closing_double_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(DotenvError, "unexpected text after closing quote"):
            parse_dotenv('A="x" y\n')

    def test_line_without_equals_is_rejected(self) -> None:
        with self.assertRaisesRegex(DotenvError, "not a valid KEY=value"):
            parse_dotenv("JUSTAWORD\n")

    def test_missing_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(DotenvError, "not a valid KEY=value"):
            parse_dotenv("=novalue\n")

    def test_key_starting_with_digit_is_rejected(self) -> None:
        with self.assertRaisesRegex(DotenvError, "not a valid KEY=value"):
            parse_dotenv("1BAD=x\n")

    def test_key_with_dot_or_dash_is_rejected(self) -> None:
        for text in ("a.b=1\n", "a-b=1\n", "a b=1\n"):
            with self.subTest(text=text), self.assertRaises(DotenvError):
                parse_dotenv(text)

    def test_duplicate_key_is_rejected_with_both_line_numbers(self) -> None:
        with self.assertRaises(DotenvError) as ctx:
            parse_dotenv("A=1\nB=2\nA=3\n")
        self.assertEqual(ctx.exception.line, 3)
        self.assertIn("duplicate key 'A'", str(ctx.exception))
        self.assertIn("first defined on line 1", str(ctx.exception))

    def test_duplicate_key_across_quoting_styles_is_rejected(self) -> None:
        with self.assertRaises(DotenvError):
            parse_dotenv("A='1'\nexport A=\"1\"\n")

    def test_duplicate_key_with_identical_value_is_still_rejected(self) -> None:
        with self.assertRaises(DotenvError):
            parse_dotenv("A=1\nA=1\n")

    def test_error_line_number_skips_blank_and_comment_lines(self) -> None:
        with self.assertRaises(DotenvError) as ctx:
            parse_dotenv("# header\n\nOK=1\n\nBROKEN='x\n")
        self.assertEqual(ctx.exception.line, 5)
        self.assertEqual(str(ctx.exception), "line 5: unterminated single-quoted value")

    def test_error_is_a_value_error_with_message_attribute(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_dotenv("nope\n")
        self.assertIsInstance(ctx.exception, DotenvError)
        self.assertEqual(ctx.exception.line, 1)
        self.assertEqual(ctx.exception.message, "not a valid KEY=value assignment")


class TestLoadDotenvFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reads_utf8_file(self) -> None:
        path = self.root / ".env"
        path.write_text("GREETING='héllo wörld'\nCOUNT=3\n", encoding="utf-8")
        self.assertEqual(load_dotenv_file(path), {"GREETING": "héllo wörld", "COUNT": "3"})

    def test_accepts_string_path(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1\n", encoding="utf-8")
        self.assertEqual(load_dotenv_file(str(path)), {"A": "1"})

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dotenv_file(self.root / "absent.env")

    def test_malformed_file_raises_dotenv_error(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1\nA=2\n", encoding="utf-8")
        with self.assertRaisesRegex(DotenvError, "line 2: duplicate key 'A'"):
            load_dotenv_file(path)


class TestWithDotenvValues(unittest.TestCase):
    def test_adds_missing_keys_and_keeps_existing_by_default(self) -> None:
        environ = {"HOME_DIR": "/home/x", "MODE": "prod"}
        merged = with_dotenv_values(environ, {"MODE": "dev", "NEW": "1"})
        self.assertEqual(merged, {"HOME_DIR": "/home/x", "MODE": "prod", "NEW": "1"})

    def test_override_replaces_existing_keys(self) -> None:
        merged = with_dotenv_values({"MODE": "prod"}, {"MODE": "dev"}, override=True)
        self.assertEqual(merged, {"MODE": "dev"})

    def test_inputs_are_not_mutated(self) -> None:
        environ = {"A": "1"}
        values = {"B": "2"}
        merged = with_dotenv_values(environ, values)
        self.assertIsNot(merged, environ)
        self.assertEqual(environ, {"A": "1"})
        self.assertEqual(values, {"B": "2"})

    def test_os_environ_is_not_mutated(self) -> None:
        key = "REPO_READY_DOTENV_TEST_SENTINEL"
        self.assertNotIn(key, os.environ)
        before = dict(os.environ)
        with_dotenv_values(os.environ, {key: "value"}, override=True)
        parse_dotenv(f"{key}=value\n")
        self.assertEqual(dict(os.environ), before)
        self.assertNotIn(key, os.environ)

    def test_empty_values_returns_copy_of_environ(self) -> None:
        environ = {"A": "1"}
        self.assertEqual(with_dotenv_values(environ, {}), {"A": "1"})


if __name__ == "__main__":
    unittest.main()

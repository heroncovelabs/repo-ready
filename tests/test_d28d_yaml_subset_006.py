import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_006 import (
    ConfigEntry,
    YamlSubsetError,
    parse,
    parse_entries,
)

NESTED = """\
# service config
name: api
server:
  host: localhost
  port: 8080
  tls:
    enabled: true
    cert: '/etc/cert.pem'
debug: false
"""


class TestHappyPaths(unittest.TestCase):
    def test_flat_mapping(self) -> None:
        self.assertEqual(parse("a: 1\nb: two\n"), {"a": 1, "b": "two"})

    def test_nested_mapping(self) -> None:
        self.assertEqual(
            parse(NESTED),
            {
                "name": "api",
                "server": {
                    "host": "localhost",
                    "port": 8080,
                    "tls": {"enabled": True, "cert": "/etc/cert.pem"},
                },
                "debug": False,
            },
        )

    def test_entries_carry_paths_and_line_numbers(self) -> None:
        self.assertEqual(
            parse_entries(NESTED),
            (
                ConfigEntry(("name",), "api", 2),
                ConfigEntry(("server", "host"), "localhost", 4),
                ConfigEntry(("server", "port"), 8080, 5),
                ConfigEntry(("server", "tls", "enabled"), True, 7),
                ConfigEntry(("server", "tls", "cert"), "/etc/cert.pem", 8),
                ConfigEntry(("debug",), False, 9),
            ),
        )

    def test_dotted_key(self) -> None:
        self.assertEqual(parse_entries(NESTED)[3].dotted_key, "server.tls.enabled")

    def test_entry_is_frozen(self) -> None:
        entry = parse_entries("a: 1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = 2  # type: ignore[misc]

    def test_preserves_source_order(self) -> None:
        result = parse("z: 1\na: 2\nm:\n  y: 3\n  b: 4\n")
        self.assertEqual(list(result), ["z", "a", "m"])
        self.assertEqual(list(result["m"]), ["y", "b"])  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_entries(NESTED), parse_entries(NESTED))
        self.assertEqual(parse(NESTED), parse(NESTED))

    def test_dedent_to_outer_level(self) -> None:
        text = "a:\n  b:\n    c: 1\n  d: 2\ne: 3\n"
        self.assertEqual(parse(text), {"a": {"b": {"c": 1}, "d": 2}, "e": 3})

    def test_any_consistent_indent_width(self) -> None:
        self.assertEqual(parse("a:\n    b: 1\n    c: 2\n"), {"a": {"b": 1, "c": 2}})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(parse("a:\n  x: 1\nb:\n  x: 2\n"), {"a": {"x": 1}, "b": {"x": 2}})


class TestScalars(unittest.TestCase):
    def value(self, text: str) -> object:
        return parse(f"k: {text}")["k"]

    def test_null(self) -> None:
        for text in ("null", "~"):
            with self.subTest(text=text):
                self.assertIsNone(self.value(text))

    def test_booleans(self) -> None:
        self.assertIs(self.value("true"), True)
        self.assertIs(self.value("false"), False)
        self.assertEqual(self.value("True"), "True")
        self.assertEqual(self.value("yes"), "yes")

    def test_integers(self) -> None:
        big = 10**30
        cases = {"0": 0, "42": 42, "-7": -7, "+3": 3, str(big): big}
        for text, expected in cases.items():
            with self.subTest(text=text):
                value = self.value(text)
                self.assertIsInstance(value, int)
                self.assertNotIsInstance(value, bool)
                self.assertEqual(value, expected)

    def test_leading_zero_is_string(self) -> None:
        self.assertEqual(self.value("007"), "007")

    def test_floats(self) -> None:
        cases = {"1.5": 1.5, "-0.25": -0.25, ".5": 0.5, "1.": 1.0, "2e3": 2000.0, "1.5E-2": 0.015}
        for text, expected in cases.items():
            with self.subTest(text=text):
                value = self.value(text)
                self.assertIsInstance(value, float)
                self.assertEqual(value, expected)

    def test_number_lookalikes_are_strings(self) -> None:
        for text in ("1e", "1.2.3", "0x1F", "1_000", ".", "-", ".inf"):
            with self.subTest(text=text):
                self.assertEqual(self.value(text), text)

    def test_plain_strings(self) -> None:
        self.assertEqual(self.value("hello world"), "hello world")
        self.assertEqual(self.value("http://example.com:80/x"), "http://example.com:80/x")
        self.assertEqual(self.value("a#b"), "a#b")

    def test_inline_comment_stripped(self) -> None:
        self.assertEqual(self.value("8080  # port"), 8080)
        self.assertEqual(self.value("hi # there"), "hi")

    def test_double_quoted(self) -> None:
        self.assertEqual(self.value('"true"'), "true")
        self.assertEqual(self.value('"42"'), "42")
        self.assertEqual(self.value('""'), "")
        self.assertEqual(self.value('" # not a comment "'), " # not a comment ")
        self.assertEqual(self.value(r'"a\"b\\c\nd\te\rf\0"'), 'a"b\\c\nd\te\rf\0')
        self.assertEqual(self.value('"x"  # note'), "x")

    def test_single_quoted(self) -> None:
        self.assertEqual(self.value("'null'"), "null")
        self.assertEqual(self.value("''"), "")
        self.assertEqual(self.value("'it''s'"), "it's")
        self.assertEqual(self.value(r"'back\slash'"), r"back\slash")
        self.assertEqual(self.value("'x' # note"), "x")

    def test_bare_key_without_children_is_null(self) -> None:
        self.assertEqual(parse("a:\nb: 1\n"), {"a": None, "b": 1})
        self.assertEqual(parse("a:"), {"a": None})
        self.assertEqual(parse("a:   # nothing\n"), {"a": None})
        self.assertEqual(parse("a:\n  b:\n"), {"a": {"b": None}})
        self.assertEqual(parse_entries("x: 1\na:\n"), (ConfigEntry(("x",), 1, 1), ConfigEntry(("a",), None, 2)))


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n  # indented comment\n", "\t\n"):
            with self.subTest(text=text):
                self.assertEqual(parse(text), {})
                self.assertEqual(parse_entries(text), ())

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse("a: 1\r\nb:\r\n  c: x\r\n"), {"a": 1, "b": {"c": "x"}})

    def test_missing_trailing_newline(self) -> None:
        self.assertEqual(parse("a: 1"), {"a": 1})

    def test_trailing_whitespace_ignored(self) -> None:
        self.assertEqual(parse("a: hi   \nb: 'q'  \n"), {"a": "hi", "b": "q"})

    def test_blank_lines_and_comments_inside_nesting(self) -> None:
        text = "a:\n\n  # comment\n  b: 1\n\n  c: 2\n"
        self.assertEqual(parse(text), {"a": {"b": 1, "c": 2}})
        self.assertEqual([e.line for e in parse_entries(text)], [4, 6])

    def test_key_characters(self) -> None:
        self.assertEqual(parse("a_b-c.d: 1\n9lives: 2\n"), {"a_b-c.d": 1, "9lives": 2})


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.message, message)
        self.assertEqual(str(ctx.exception), f"line {line}: {message}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 1, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    parse_entries(bad)  # type: ignore[arg-type]

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text\n", 2, "expected 'key: value'")

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1\n", 1, "expected 'key: value'")

    def test_invalid_key(self) -> None:
        self.assert_error("bad key: 1\n", 1, "expected 'key: value'")
        self.assert_error(": 1\n", 1, "expected 'key: value'")
        self.assert_error('"a": 1\n', 1, "expected 'key: value'")

    def test_duplicate_keys(self) -> None:
        self.assert_error("a: 1\na: 2\n", 2, "duplicate key 'a'")
        self.assert_error("s:\n  x: 1\n  x: 2\n", 3, "duplicate key 's.x'")
        self.assert_error("s:\n  x: 1\ns: 2\n", 3, "duplicate key 's'")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("a: 1\n  b: 2\n", 2, "inconsistent indentation")
        self.assert_error("  a: 1\n", 1, "inconsistent indentation")

    def test_dedent_to_unknown_level(self) -> None:
        self.assert_error("a:\n    b: 1\n  c: 2\n", 3, "inconsistent indentation")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1\n", 2, "indentation must use spaces only")
        self.assert_error("a:\n  \tb: 1\n", 2, "indentation must use spaces only")

    def test_sequences_rejected(self) -> None:
        self.assert_error("a:\n  - 1\n", 2, "sequences are not supported")
        self.assert_error("-\n", 1, "sequences are not supported")

    def test_unsupported_syntax(self) -> None:
        for char in "[]{}&*!|>%@`":
            with self.subTest(char=char):
                self.assert_error(f"a: {char}x\n", 1, f"unsupported syntax starting with {char!r}")

    def test_unterminated_strings(self) -> None:
        self.assert_error('a: "open\n', 1, "unterminated double-quoted string")
        self.assert_error('a: "ends with \\"\n', 1, "unterminated double-quoted string")
        self.assert_error("a: 'open\n", 1, "unterminated single-quoted string")

    def test_invalid_escape(self) -> None:
        self.assert_error('a: "\\q"\n', 1, "invalid escape sequence '\\q'")

    def test_text_after_closing_quote(self) -> None:
        self.assert_error('a: "x" y\n', 1, "unexpected text after closing quote")
        self.assert_error('a: "x"y\n', 1, "unexpected text after closing quote")
        self.assert_error("a: 'x'#c\n", 1, "unexpected text after closing quote")

    def test_error_reports_first_bad_line(self) -> None:
        self.assert_error("ok: 1\n\n# c\nbad\nalso bad\n", 4, "expected 'key: value'")


if __name__ == "__main__":
    unittest.main()

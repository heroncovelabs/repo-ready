import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_126 import (
    ConfigEntry,
    YamlSubsetError,
    parse_config,
    parse_entries,
)

SAMPLE = """\
# service config
name: api
port: 8080

database:
  host: db.local
  pool:
    size: 10
    timeout: 2.5
  enabled: true
debug: false
"""


class TestHappyPath(unittest.TestCase):
    def test_nested_mapping(self) -> None:
        self.assertEqual(
            parse_config(SAMPLE),
            {
                "name": "api",
                "port": 8080,
                "database": {
                    "host": "db.local",
                    "pool": {"size": 10, "timeout": 2.5},
                    "enabled": True,
                },
                "debug": False,
            },
        )

    def test_entries_have_paths_and_line_numbers(self) -> None:
        self.assertEqual(
            parse_entries(SAMPLE),
            (
                ConfigEntry(("name",), "api", 2),
                ConfigEntry(("port",), 8080, 3),
                ConfigEntry(("database", "host"), "db.local", 6),
                ConfigEntry(("database", "pool", "size"), 10, 8),
                ConfigEntry(("database", "pool", "timeout"), 2.5, 9),
                ConfigEntry(("database", "enabled"), True, 10),
                ConfigEntry(("debug",), False, 11),
            ),
        )

    def test_dotted_key(self) -> None:
        entry = parse_entries("a:\n  b:\n    c: 1\n")[0]
        self.assertEqual(entry.dotted_key, "a.b.c")

    def test_entry_is_frozen(self) -> None:
        entry = parse_entries("a: 1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = 2  # type: ignore[misc]

    def test_document_order_is_preserved(self) -> None:
        result = parse_config("zeta: 1\nalpha: 2\nmid:\n  y: 3\n  b: 4\n")
        self.assertEqual(list(result), ["zeta", "alpha", "mid"])
        self.assertEqual(list(result["mid"]), ["y", "b"])  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_entries(SAMPLE), parse_entries(SAMPLE))
        self.assertEqual(parse_config(SAMPLE), parse_config(SAMPLE))

    def test_dedent_multiple_levels(self) -> None:
        text = "a:\n  b:\n    c:\n      d: 1\ne: 2\n"
        self.assertEqual(parse_config(text), {"a": {"b": {"c": {"d": 1}}}, "e": 2})


class TestScalars(unittest.TestCase):
    def value(self, raw: str) -> object:
        return parse_config(f"k: {raw}")["k"]

    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "~": None,
            "true": True,
            "false": False,
            "0": 0,
            "-0": 0,
            "42": 42,
            "+7": 7,
            "-13": -13,
            "3.25": 3.25,
            "-0.5": -0.5,
            "1e3": 1000.0,
            "2.5E-2": 0.025,
            "hello world": "hello world",
            "True": "True",
            "NULL": "NULL",
            "007": "007",
            "1.": "1.",
            ".5": ".5",
            "inf": "inf",
            "1_000": "1_000",
            "a#b": "a#b",
            "http://x/y": "http://x/y",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                actual = self.value(raw)
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), type(expected))

    def test_large_integer_boundary(self) -> None:
        big = str(2**64)
        self.assertEqual(self.value(big), 2**64)
        self.assertEqual(self.value("-" + big), -(2**64))

    def test_double_quoted(self) -> None:
        self.assertEqual(self.value('"42"'), "42")
        self.assertEqual(self.value('"true"'), "true")
        self.assertEqual(self.value('""'), "")
        self.assertEqual(self.value(r'"a\"b\\c\nd\te\r"'), 'a"b\\c\nd\te\r')
        self.assertEqual(self.value('"has # hash"'), "has # hash")
        self.assertEqual(self.value('"x: y"'), "x: y")

    def test_single_quoted(self) -> None:
        self.assertEqual(self.value("'null'"), "null")
        self.assertEqual(self.value("''"), "")
        self.assertEqual(self.value("'it''s'"), "it's")
        self.assertEqual(self.value(r"'raw\n'"), "raw\\n")

    def test_inline_comments(self) -> None:
        self.assertEqual(self.value("5  # five"), 5)
        self.assertEqual(self.value('"q" # note'), "q")
        self.assertEqual(self.value("'q'   "), "q")

    def test_unicode_value(self) -> None:
        self.assertEqual(self.value("héllo ✓"), "héllo ✓")


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n  # indented comment", " \t \n"):
            with self.subTest(text=text):
                self.assertEqual(parse_config(text), {})
                self.assertEqual(parse_entries(text), ())

    def test_key_without_value_is_null(self) -> None:
        self.assertEqual(parse_config("a:\nb: 1\n"), {"a": None, "b": 1})
        self.assertEqual(parse_config("a:"), {"a": None})
        self.assertEqual(parse_config("a: # nothing here"), {"a": None})
        self.assertEqual(parse_entries("a:\nb: 1"), (ConfigEntry(("a",), None, 1), ConfigEntry(("b",), 1, 2)))

    def test_trailing_null_in_nested_mapping(self) -> None:
        self.assertEqual(parse_config("a:\n  b:\nc: 1"), {"a": {"b": None}, "c": 1})
        self.assertEqual(
            parse_entries("a:\n  b:\nc: 1"),
            (ConfigEntry(("a", "b"), None, 2), ConfigEntry(("c",), 1, 3)),
        )

    def test_comments_and_blank_lines_inside_mapping(self) -> None:
        text = "a:\n\n  # comment\n  b: 1\n\n  c: 2\n"
        self.assertEqual(parse_config(text), {"a": {"b": 1, "c": 2}})
        self.assertEqual([e.line for e in parse_entries(text)], [4, 6])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_config("a:\r\n  b: x\r\nc: 1\r\n"), {"a": {"b": "x"}, "c": 1})

    def test_trailing_whitespace_ignored(self) -> None:
        self.assertEqual(parse_config("a: value   \nb:   \n"), {"a": "value", "b": None})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(parse_config("a:\n  x: 1\nb:\n  x: 2"), {"a": {"x": 1}, "b": {"x": 2}})

    def test_key_characters(self) -> None:
        self.assertEqual(parse_config("_a-b_9: 1\nKey: 2"), {"_a-b_9": 1, "Key": 2})


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.message, message)
        self.assertEqual(str(ctx.exception), f"line {line}: {message}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 1, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_config(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    parse_entries(bad)  # type: ignore[arg-type]

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text", 2, "expected 'key: value'")

    def test_invalid_key(self) -> None:
        for text in ("1a: x", "a b: x", "a:b", "'a': x", ": x"):
            with self.subTest(text=text):
                self.assert_error(text, 1, "invalid key or missing space after ':'")

    def test_duplicate_key(self) -> None:
        self.assert_error("a: 1\nb: 2\na: 3", 3, "duplicate key 'a'")
        self.assert_error("m:\n  a: 1\n  a: 2", 3, "duplicate key 'a'")
        self.assert_error("m:\nm: 1", 2, "duplicate key 'm'")

    def test_odd_indentation(self) -> None:
        self.assert_error("a:\n   b: 1", 2, "indentation must be a multiple of 2 spaces")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1", 2, "tabs are not allowed in indentation")
        self.assert_error("a:\n  \tb: 1", 2, "tabs are not allowed in indentation")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("a: 1\n  b: 2", 2, "unexpected indentation")
        self.assert_error("  a: 1", 1, "unexpected indentation")
        self.assert_error("a:\n    b: 1", 2, "unexpected indentation")

    def test_sequences_rejected(self) -> None:
        self.assert_error("a:\n  - x", 2, "sequences are not supported")
        self.assert_error("-", 1, "sequences are not supported")
        self.assert_error("a: - x", 1, "sequences are not supported")

    def test_unsupported_syntax(self) -> None:
        for indicator in "[{&*!|>%@`":
            with self.subTest(indicator=indicator):
                self.assert_error(
                    f"a: {indicator}x", 1, f"unsupported syntax starting with {indicator!r}"
                )

    def test_inline_mapping_rejected(self) -> None:
        self.assert_error("a: b: c", 1, "nested mappings must start on a new line")
        self.assert_error("a: b:", 1, "nested mappings must start on a new line")

    def test_quoted_string_errors(self) -> None:
        self.assert_error('a: "open', 1, "unterminated double-quoted string")
        self.assert_error("a: 'open", 1, "unterminated single-quoted string")
        self.assert_error('a: "bad\\q"', 1, "invalid escape sequence")
        self.assert_error('a: "trailing\\', 1, "invalid escape sequence")
        self.assert_error('a: "x" y', 1, "unexpected text after closing quote")
        self.assert_error("a: 'x'y", 1, "unexpected text after closing quote")

    def test_error_reports_first_bad_line(self) -> None:
        self.assert_error("a: 1\n\n# c\nb: 'x\nc d", 4, "unterminated single-quoted string")

    def test_error_does_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(f'token: "{secret}\\z"')
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

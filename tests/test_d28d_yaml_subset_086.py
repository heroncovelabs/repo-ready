import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_086 import (
    ConfigDocument,
    ConfigEntry,
    ConfigSyntaxError,
    parse_config,
)

SAMPLE = """\
# service settings
name: api
port: 8080
debug: false

database:
  host: db.internal  # primary
  timeout: 2.5
  pool:
    min: 1
    max: 10
owner: ~
"""


class TestHappyPath(unittest.TestCase):
    def test_nested_document(self) -> None:
        doc = parse_config(SAMPLE)
        self.assertEqual(
            doc.data,
            {
                "name": "api",
                "port": 8080,
                "debug": False,
                "database": {
                    "host": "db.internal",
                    "timeout": 2.5,
                    "pool": {"min": 1, "max": 10},
                },
                "owner": None,
            },
        )

    def test_entries_have_paths_and_line_numbers_in_source_order(self) -> None:
        doc = parse_config(SAMPLE)
        self.assertEqual(
            [(e.dotted_key, e.value, e.line) for e in doc.entries],
            [
                ("name", "api", 2),
                ("port", 8080, 3),
                ("debug", False, 4),
                ("database.host", "db.internal", 7),
                ("database.timeout", 2.5, 8),
                ("database.pool.min", 1, 10),
                ("database.pool.max", 10, 11),
                ("owner", None, 12),
            ],
        )
        self.assertEqual(doc.entries[5].path, ("database", "pool", "min"))

    def test_mapping_order_follows_source(self) -> None:
        doc = parse_config("b: 1\na: 2\nc: 3\n")
        self.assertEqual(list(doc.data), ["b", "a", "c"])

    def test_deterministic_results(self) -> None:
        self.assertEqual(parse_config(SAMPLE), parse_config(SAMPLE))

    def test_results_are_frozen(self) -> None:
        doc = parse_config("a: 1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries[0].value = 2  # type: ignore[misc]

    def test_dedent_across_several_levels(self) -> None:
        doc = parse_config("a:\n  b:\n    c:\n      d: 1\ne: 2\n")
        self.assertEqual(doc.data, {"a": {"b": {"c": {"d": 1}}}, "e": 2})

    def test_crlf_and_trailing_whitespace(self) -> None:
        doc = parse_config("a: 1  \r\nb:\r\n  c: x\r\n")
        self.assertEqual(doc.data, {"a": 1, "b": {"c": "x"}})


class TestScalars(unittest.TestCase):
    def value(self, raw: str) -> object:
        return parse_config(f"k: {raw}").data["k"]

    def test_null(self) -> None:
        for raw in ("null", "Null", "NULL", "~"):
            with self.subTest(raw=raw):
                self.assertIsNone(self.value(raw))

    def test_booleans(self) -> None:
        for raw, expected in (("true", True), ("True", True), ("FALSE", False), ("false", False)):
            with self.subTest(raw=raw):
                self.assertIs(self.value(raw), expected)

    def test_integers(self) -> None:
        for raw, expected in (("0", 0), ("-7", -7), ("+3", 3), ("9223372036854775808", 2**63)):
            with self.subTest(raw=raw):
                value = self.value(raw)
                self.assertIsInstance(value, int)
                self.assertNotIsInstance(value, bool)
                self.assertEqual(value, expected)

    def test_floats(self) -> None:
        for raw, expected in (("0.5", 0.5), ("-1.25", -1.25), ("1e3", 1000.0), ("2.5E-2", 0.025)):
            with self.subTest(raw=raw):
                value = self.value(raw)
                self.assertIsInstance(value, float)
                self.assertEqual(value, expected)

    def test_ambiguous_numbers_stay_strings(self) -> None:
        for raw in ("007", "1.", ".5", "1_000", "0x1F", "1.2.3", "inf", "nan", "yes"):
            with self.subTest(raw=raw):
                self.assertEqual(self.value(raw), raw)

    def test_plain_strings_keep_inner_characters(self) -> None:
        self.assertEqual(self.value("hello world"), "hello world")
        self.assertEqual(self.value("a#b"), "a#b")
        self.assertEqual(self.value("http://x:80/p"), "http://x:80/p")
        self.assertEqual(self.value("v1 # note"), "v1")

    def test_double_quoted(self) -> None:
        self.assertEqual(self.value('"42"'), "42")
        self.assertEqual(self.value('"true"'), "true")
        self.assertEqual(self.value('""'), "")
        self.assertEqual(self.value('"a # b"  # c'), "a # b")
        self.assertEqual(self.value(r'"q\"\\\n\t\r"'), 'q"\\\n\t\r')

    def test_single_quoted(self) -> None:
        self.assertEqual(self.value("'it''s'"), "it's")
        self.assertEqual(self.value(r"'no\escape'"), r"no\escape")
        self.assertEqual(self.value("''"), "")

    def test_secret_like_values_are_plain_strings(self) -> None:
        self.assertEqual(self.value("hunter2"), "hunter2")


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n", "# only a comment\n  # indented comment"):
            with self.subTest(text=text):
                self.assertEqual(parse_config(text), ConfigDocument({}, ()))

    def test_key_without_value_is_null(self) -> None:
        doc = parse_config("a:\nb: 1\nc:  # nothing\n")
        self.assertEqual(doc.data, {"a": None, "b": 1, "c": None})
        self.assertEqual(
            doc.entries,
            (
                ConfigEntry(("a",), None, 1),
                ConfigEntry(("b",), 1, 2),
                ConfigEntry(("c",), None, 3),
            ),
        )

    def test_empty_key_before_dedent_is_null(self) -> None:
        doc = parse_config("a:\n  b:\nc: 1\n")
        self.assertEqual(doc.data, {"a": {"b": None}, "c": 1})
        self.assertEqual([e.dotted_key for e in doc.entries], ["a.b", "c"])

    def test_blank_lines_and_comments_inside_blocks(self) -> None:
        doc = parse_config("a:\n\n  # note\n  b: 1\n")
        self.assertEqual(doc.data, {"a": {"b": 1}})
        self.assertEqual(doc.entries[0].line, 4)

    def test_key_characters(self) -> None:
        doc = parse_config("_x.y-z9: 1")
        self.assertEqual(doc.data, {"_x.y-z9": 1})

    def test_same_key_in_different_mappings(self) -> None:
        doc = parse_config("a:\n  k: 1\nb:\n  k: 2\n")
        self.assertEqual(doc.data, {"a": {"k": 1}, "b": {"k": 2}})


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(ConfigSyntaxError) as ctx:
            parse_config(text)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.message, message)
        self.assertEqual(str(ctx.exception), f"line {line}: {message}")

    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_config(bad)  # type: ignore[arg-type]

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text\n", 2, "expected 'key: value'")

    def test_invalid_keys(self) -> None:
        for text in ("1a: x", "-a: x", ": x", '"a": x', "a b: x"):
            with self.subTest(text=text):
                self.assert_error(text, 1, "expected 'key: value'")

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1", 1, "expected a space after ':'")

    def test_duplicate_keys(self) -> None:
        self.assert_error("a: 1\na: 2", 2, "duplicate key 'a'")
        self.assert_error("a:\nb: 1\na: 2", 3, "duplicate key 'a'")
        self.assert_error("s:\n  k: 1\n  k: 2", 3, "duplicate key 's.k'")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1", 2, "indentation must use spaces only")
        self.assert_error("a:\n  \tb: 1", 2, "indentation must use spaces only")

    def test_odd_indentation(self) -> None:
        self.assert_error("a:\n   b: 1", 2, "indentation must be a multiple of 2 spaces")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("  a: 1", 1, "unexpected indentation")
        self.assert_error("a: 1\n  b: 2", 2, "unexpected indentation")
        self.assert_error("a:\n    b: 1", 2, "unexpected indentation")

    def test_unsupported_values(self) -> None:
        for raw in ("[1, 2]", "{a: 1}", "&anchor", "*ref", "!tag x", "|", ">", "- item", "-"):
            with self.subTest(raw=raw):
                self.assert_error(f"k: {raw}", 1, "unsupported value syntax")

    def test_sequence_item_line(self) -> None:
        self.assert_error("items:\n  - a", 2, "expected 'key: value'")

    def test_unterminated_quotes(self) -> None:
        self.assert_error('k: "abc', 1, "unterminated quoted string")
        self.assert_error("k: 'abc", 1, "unterminated quoted string")
        self.assert_error('k: "abc\\"', 1, "unterminated quoted string")

    def test_invalid_escape(self) -> None:
        self.assert_error(r'k: "\x41"', 1, "invalid escape sequence '\\x'")

    def test_trailing_text_after_quoted_string(self) -> None:
        self.assert_error('k: "a" b', 1, "unexpected characters after quoted string")


if __name__ == "__main__":
    unittest.main()

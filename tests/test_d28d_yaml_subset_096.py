import unittest

from repo_ready.d28d_yaml_subset_096 import (
    DEFAULT_MAX_DEPTH,
    Document,
    Entry,
    YamlSubsetError,
    parse,
    parse_document,
)

CONFIG = """\
# service config
name: repo-ready
version: 3
ratio: 0.25
debug: false
database:
  host: "db.local"   # quoted
  port: 5432
  options:
    timeout: 1.5e2
    label: 'it''s'

empty:
owner: ~
"""


class TestHappyPath(unittest.TestCase):
    def test_parses_nested_config(self) -> None:
        self.assertEqual(
            parse(CONFIG),
            {
                "name": "repo-ready",
                "version": 3,
                "ratio": 0.25,
                "debug": False,
                "database": {
                    "host": "db.local",
                    "port": 5432,
                    "options": {"timeout": 150.0, "label": "it's"},
                },
                "empty": None,
                "owner": None,
            },
        )

    def test_entries_have_paths_and_line_numbers_in_source_order(self) -> None:
        document = parse_document(CONFIG)
        self.assertIsInstance(document, Document)
        self.assertEqual(
            [(entry.dotted_key, entry.line) for entry in document.entries],
            [
                ("name", 2),
                ("version", 3),
                ("ratio", 4),
                ("debug", 5),
                ("database.host", 7),
                ("database.port", 8),
                ("database.options.timeout", 10),
                ("database.options.label", 11),
                ("empty", 13),
                ("owner", 14),
            ],
        )
        self.assertEqual(document.entries[4], Entry(("database", "host"), "db.local", 7))

    def test_key_order_is_preserved_and_deterministic(self) -> None:
        text = "zeta: 1\nalpha: 2\nmid:\n  b: 1\n  a: 2\n"
        self.assertEqual(list(parse(text)), ["zeta", "alpha", "mid"])
        self.assertEqual(list(parse(text)["mid"]), ["b", "a"])
        self.assertEqual(parse_document(text), parse_document(text))

    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "~": None,
            "true": True,
            "false": False,
            "0": 0,
            "-12": -12,
            "+7": 7,
            "3.0": 3.0,
            "-0.5": -0.5,
            "2.5E-3": 0.0025,
            "007": "007",
            "1.": "1.",
            ".5": ".5",
            "True": "True",
            "yes": "yes",
            "12:30": "12:30",
            "http://example.com/a#frag": "http://example.com/a#frag",
            "hello world": "hello world",
            '"true"': "true",
            "'42'": "42",
            '""': "",
            "''": "",
            '"a\\"b\\\\c\\nd\\te"': 'a"b\\c\nd\te',
            '"x: y # z"': "x: y # z",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                value = parse(f"key: {raw}\n")["key"]
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_inline_comments(self) -> None:
        self.assertEqual(
            parse("a: 1 # one\nb: x#y\nc: 'q' # c\nd:  # none\n"),
            {"a": 1, "b": "x#y", "c": "q", "d": None},
        )

    def test_dedent_to_outer_level(self) -> None:
        text = "a:\n    b:\n        c: 1\n    d: 2\ne: 3\n"
        self.assertEqual(parse(text), {"a": {"b": {"c": 1}, "d": 2}, "e": 3})

    def test_open_key_followed_by_sibling_is_null(self) -> None:
        document = parse_document("a:\nb: 1\n")
        self.assertEqual(document.data, {"a": None, "b": 1})
        self.assertEqual(document.entries[0], Entry(("a",), None, 1))


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n  # indented comment"):
            with self.subTest(text=text):
                self.assertEqual(parse_document(text), Document(data={}, entries=()))

    def test_line_endings_and_bom(self) -> None:
        self.assertEqual(parse("\ufeffa: 1\r\nb:\r  c: 2"), {"a": 1, "b": {"c": 2}})
        self.assertEqual(parse_document("\r\n\r\nx: 1").entries[0].line, 3)

    def test_trailing_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse("a: 1   \nb:   \n  c: x  \n"), {"a": 1, "b": {"c": "x"}})

    def test_max_depth_boundary(self) -> None:
        text = "a:\n b:\n  c: 1\n"
        self.assertEqual(parse(text, max_depth=3), {"a": {"b": {"c": 1}}})
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text, max_depth=2)
        self.assertEqual(ctx.exception.line, 3)
        self.assertEqual(parse("a: 1\n", max_depth=1), {"a": 1})
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)

    def test_keys_allow_underscores_dashes_and_digits(self) -> None:
        self.assertEqual(parse("_a-b9: 1\n"), {"_a-b9": 1})

    def test_documents_are_independent(self) -> None:
        first = parse("a:\n  b: 1\n")
        first["a"]["b"] = 2
        self.assertEqual(parse("a:\n  b: 1\n"), {"a": {"b": 1}})


class TestSyntaxErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(fragment, ctx.exception.message)
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_malformed_records(self) -> None:
        cases = [
            ("a: 1\njust text\n", 2, "expected 'key: value'"),
            ("1a: x\n", 1, "expected 'key: value'"),
            ('"q": 1\n', 1, "expected 'key: value'"),
            ("a:1\n", 1, "space after ':'"),
            ("a: 1\n\ta: 2\n", 2, "tabs"),
            ("a:\n \tb: 1\n", 2, "tabs"),
            ("- item\n", 1, "sequences"),
            ("a: - item\n", 1, "sequences"),
            ("a: [1, 2]\n", 1, "unsupported syntax"),
            ("a: {b: 1}\n", 1, "unsupported syntax"),
            ("a: &anchor x\n", 1, "unsupported syntax"),
            ("a: |\n", 1, "unsupported syntax"),
            ("a: b: c\n", 1, "own line"),
            ("a: b:\n", 1, "own line"),
            ('a: "open\n', 1, "unterminated double-quoted"),
            ("a: 'open\n", 1, "unterminated single-quoted"),
            ('a: "x" y\n', 1, "after closing quote"),
            ("a: 'x'y\n", 1, "after closing quote"),
            ('a: "\\q"\n', 1, "invalid escape"),
        ]
        for text, line, fragment in cases:
            with self.subTest(text=text):
                self.assert_error(text, line, fragment)

    def test_indentation_errors(self) -> None:
        self.assert_error("  a: 1\n", 1, "unexpected indentation")
        self.assert_error("a: 1\n  b: 2\n", 2, "unexpected indentation")
        self.assert_error("a:\n  b: 1\n    c: 2\n", 3, "unexpected indentation")
        self.assert_error("a:\n    b: 1\n  c: 2\n", 3, "dedent")

    def test_duplicate_keys(self) -> None:
        self.assert_error("a: 1\na: 2\n", 2, "duplicate key 'a'")
        self.assert_error("a:\n  b: 1\n  b: 2\n", 3, "duplicate key 'b'")
        self.assert_error("a:\n  b: 1\na: 2\n", 3, "duplicate key 'a'")
        self.assertEqual(parse("a:\n  k: 1\nb:\n  k: 2\n"), {"a": {"k": 1}, "b": {"k": 2}})

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(YamlSubsetError, ValueError))


class TestInputValidation(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        for text in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(text=text), self.assertRaises(TypeError):
                parse_document(text)  # type: ignore[arg-type]

    def test_rejects_bad_max_depth(self) -> None:
        for max_depth in (0, -1, True, 1.5, "3", None):
            with self.subTest(max_depth=max_depth), self.assertRaises(ValueError):
                parse("a: 1\n", max_depth=max_depth)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

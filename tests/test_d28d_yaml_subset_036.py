import unittest

from repo_ready.d28d_yaml_subset_036 import (
    Document,
    Entry,
    YamlSubsetError,
    flatten,
    parse,
    parse_document,
    parse_scalar,
)

CONFIG = """\
# service config
name: api
port: 8080
debug: false
ratio: 0.75
database:
  host: "db.local"  # primary
  pool:
    min: 1
    max: 10
  user: 'o''brien'
empty:
tail: ~
"""


class TestParse(unittest.TestCase):
    def test_nested_document(self) -> None:
        self.assertEqual(
            parse(CONFIG),
            {
                "name": "api",
                "port": 8080,
                "debug": False,
                "ratio": 0.75,
                "database": {"host": "db.local", "pool": {"min": 1, "max": 10}, "user": "o'brien"},
                "empty": None,
                "tail": None,
            },
        )

    def test_preserves_source_order(self) -> None:
        data = parse("zeta: 1\nalpha: 2\nmid:\n  b: 1\n  a: 2\n")
        self.assertEqual(list(data), ["zeta", "alpha", "mid"])
        self.assertEqual(list(data["mid"]), ["b", "a"])

    def test_is_deterministic(self) -> None:
        self.assertEqual(parse_document(CONFIG), parse_document(CONFIG))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n  # indented comment"):
            with self.subTest(text=text):
                self.assertEqual(parse_document(text), Document({}, ()))

    def test_crlf_and_missing_final_newline(self) -> None:
        self.assertEqual(parse("a: 1\r\nb:\r\n  c: x"), {"a": 1, "b": {"c": "x"}})

    def test_dedent_across_multiple_levels(self) -> None:
        text = "a:\n  b:\n    c:\n      d: 1\ne: 2\n"
        self.assertEqual(parse(text), {"a": {"b": {"c": {"d": 1}}}, "e": 2})

    def test_custom_indent_width_within_block(self) -> None:
        self.assertEqual(parse("a:\n    b: 1\n    c: 2\n"), {"a": {"b": 1, "c": 2}})

    def test_blank_lines_and_comments_inside_blocks(self) -> None:
        text = "a:\n\n  # note\n  b: 1\n\nc: 2\n"
        self.assertEqual(parse(text), {"a": {"b": 1}, "c": 2})

    def test_key_with_trailing_comment_opens_block(self) -> None:
        self.assertEqual(parse("a:  # section\n  b: 1\n"), {"a": {"b": 1}})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(parse("a:\n  x: 1\nb:\n  x: 2\n"), {"a": {"x": 1}, "b": {"x": 2}})

    def test_key_charset(self) -> None:
        self.assertEqual(parse("_a.b-c9: 1\n"), {"_a.b-c9": 1})


class TestEntries(unittest.TestCase):
    def test_entries_have_paths_and_line_numbers(self) -> None:
        entries = parse_document(CONFIG).entries
        self.assertEqual(
            [(e.dotted_key, e.line) for e in entries],
            [
                ("name", 2),
                ("port", 3),
                ("debug", 4),
                ("ratio", 5),
                ("database.host", 7),
                ("database.pool.min", 9),
                ("database.pool.max", 10),
                ("database.user", 11),
                ("empty", 12),
                ("tail", 13),
            ],
        )
        self.assertEqual(entries[5], Entry(("database", "pool", "min"), 1, 9))

    def test_flatten(self) -> None:
        self.assertEqual(flatten("a:\n  b: 1\nc: x\n"), {"a.b": 1, "c": "x"})
        self.assertEqual(flatten(""), {})

    def test_entry_is_frozen(self) -> None:
        entry = Entry(("a",), 1, 1)
        with self.assertRaises(AttributeError):
            entry.line = 2  # type: ignore[misc]


class TestParseScalar(unittest.TestCase):
    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "~": None,
            "": None,
            "true": True,
            "false": False,
            "0": 0,
            "-5": -5,
            "+7": 7,
            "123456789012345678901234567890": 123456789012345678901234567890,
            "1.5": 1.5,
            "-0.25": -0.25,
            "2.0e3": 2000.0,
            "1.0E-2": 0.01,
            "hello world": "hello world",
            "True": "True",
            "007": "007",
            "1.": "1.",
            ".5": ".5",
            "1e5": "1e5",
            "http://x.io/a#b": "http://x.io/a#b",
            "a: b": "a: b",
            "-x": "-x",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                value = parse_scalar(raw)
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_comments(self) -> None:
        self.assertEqual(parse_scalar("42 # answer"), 42)
        self.assertIsNone(parse_scalar("# just a comment"))
        self.assertEqual(parse_scalar('"a # b"  # c'), "a # b")

    def test_quoted_strings(self) -> None:
        self.assertEqual(parse_scalar('"line\\nnext\\t\\"q\\" \\\\"'), 'line\nnext\t"q" \\')
        self.assertEqual(parse_scalar('"true"'), "true")
        self.assertEqual(parse_scalar("'42'"), "42")
        self.assertEqual(parse_scalar("''"), "")
        self.assertEqual(parse_scalar("'it''s'"), "it's")
        self.assertEqual(parse_scalar("'back\\slash'"), "back\\slash")

    def test_rejects_malformed_scalars(self) -> None:
        malformed = (
            '"open', "'open", '"bad \\x"', '"a" b', "'a' b",
            "[1, 2]", "{a: 1}", "&anchor", "*ref", "!tag x", "|", ">", "- item", "-",
        )
        for raw in malformed:
            with self.subTest(raw=raw), self.assertRaises(YamlSubsetError):
                parse_scalar(raw)

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            parse_scalar(5)  # type: ignore[arg-type]
        for line in (0, -1, True, "1"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_scalar("x", line)  # type: ignore[arg-type]


class TestSyntaxErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(fragment, ctx.exception.message)
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_error_cases(self) -> None:
        cases = [
            ("a: 1\na: 2\n", 2, "duplicate key 'a'"),
            ("a:\n  b: 1\na: 2\n", 3, "duplicate key 'a'"),
            ("a:\nb: 1\na: 2\n", 3, "duplicate key 'a'"),
            ("  a: 1\n", 1, "inconsistent indentation"),
            ("a: 1\n  b: 2\n", 2, "inconsistent indentation"),
            ("a:\n    b: 1\n  c: 2\n", 3, "inconsistent indentation"),
            ("a:\n\tb: 1\n", 2, "tabs"),
            ("a:\n  \tb: 1\n", 2, "tabs"),
            ("ok: 1\n- item\n", 2, "sequences"),
            ("ok: 1\njust text\n", 2, "expected ':'"),
            ("a:1\n", 1, "space after ':'"),
            ("9a: 1\n", 1, "expected a key"),
            (": 1\n", 1, "expected a key"),
            ("a: [1]\n", 1, "unsupported"),
            ("x: 1\ny: \"open\n", 2, "unterminated"),
        ]
        for text, line, fragment in cases:
            with self.subTest(text=text):
                self.assert_error(text, line, fragment)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse("a: 1\na: 2\n")

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_document(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

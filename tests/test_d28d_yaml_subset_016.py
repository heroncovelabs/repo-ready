import unittest

from repo_ready.d28d_yaml_subset_016 import Entry, ParsedConfig, YamlSubsetError, loads, parse

CONFIG = """\
# service config
name: api
port: 8080
debug: false

database:
  host: db.local  # primary
  port: 5432
  pool:
    size: 10
    timeout: 2.5
  replica:
retries: 3
"""


class TestParseHappyPath(unittest.TestCase):
    def test_nested_data(self) -> None:
        self.assertEqual(
            loads(CONFIG),
            {
                "name": "api",
                "port": 8080,
                "debug": False,
                "database": {
                    "host": "db.local",
                    "port": 5432,
                    "pool": {"size": 10, "timeout": 2.5},
                    "replica": None,
                },
                "retries": 3,
            },
        )

    def test_entries_have_paths_and_line_numbers(self) -> None:
        entries = parse(CONFIG).entries
        self.assertEqual(
            [(entry.dotted_key, entry.line) for entry in entries],
            [
                ("name", 2),
                ("port", 3),
                ("debug", 4),
                ("database.host", 7),
                ("database.port", 8),
                ("database.pool.size", 10),
                ("database.pool.timeout", 11),
                ("database.replica", 12),
                ("retries", 13),
            ],
        )
        self.assertEqual(entries[5], Entry(("database", "pool", "size"), 10, 10))

    def test_key_order_follows_source(self) -> None:
        data = loads("zeta: 1\nalpha:\n  b: 2\nmid: 3\n")
        self.assertEqual(list(data), ["zeta", "alpha", "mid"])

    def test_is_deterministic(self) -> None:
        self.assertEqual(parse(CONFIG), parse(CONFIG))

    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "~": None,
            "true": True,
            "false": False,
            "0": 0,
            "-7": -7,
            "+42": 42,
            "1.5": 1.5,
            "-2.0e3": -2000.0,
            "0.25E-2": 0.0025,
            "007": "007",
            "1.": "1.",
            "True": "True",
            "hello world": "hello world",
            "a:b": "a:b",
            "x#y": "x#y",
            "https://example.com/a?b=1": "https://example.com/a?b=1",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                value = loads(f"k: {text}\n")["k"]
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_quoted_strings(self) -> None:
        cases = {
            '"true"': "true",
            '"12"': "12",
            '""': "",
            '"a \\"b\\" \\\\ c"': 'a "b" \\ c',
            '"line\\nnext\\tend"': "line\nnext\tend",
            '"# not a comment"': "# not a comment",
            '"x" # trailing': "x",
            "'it''s'": "it's",
            "''": "",
            "'[raw] \\n'": "[raw] \\n",
            "'y'  # note": "y",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(loads(f"k: {text}\n")["k"], expected)

    def test_comments_blank_lines_and_crlf(self) -> None:
        text = "\r\n# top\r\na: 1\r\n\r\n   # indented comment\r\nb:  # opens block\r\n  c: x  \r\n"
        self.assertEqual(loads(text), {"a": 1, "b": {"c": "x"}})

    def test_key_characters(self) -> None:
        self.assertEqual(loads("_a.b-c9: v\n"), {"_a.b-c9": "v"})

    def test_dedent_multiple_levels(self) -> None:
        text = "a:\n  b:\n    c:\n      d: 1\ne: 2\n"
        self.assertEqual(loads(text), {"a": {"b": {"c": {"d": 1}}}, "e": 2})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(loads("a:\n  x: 1\nb:\n  x: 2\n"), {"a": {"x": 1}, "b": {"x": 2}})


class TestParseEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\t\n", "# only a comment\n"):
            with self.subTest(text=text):
                self.assertEqual(parse(text), ParsedConfig({}, ()))

    def test_trailing_open_key_is_null(self) -> None:
        result = parse("a: 1\nlast:")
        self.assertEqual(result.data, {"a": 1, "last": None})
        self.assertEqual(result.entries[-1], Entry(("last",), None, 2))

    def test_no_trailing_newline(self) -> None:
        self.assertEqual(loads("a: 1"), {"a": 1})

    def test_large_integer_boundary(self) -> None:
        big = 2**64 + 1
        self.assertEqual(loads(f"n: {big}\nm: -{big}\n"), {"n": big, "m": -big})


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(fragment, ctx.exception.message)
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(YamlSubsetError, ValueError))

    def test_syntax_errors(self) -> None:
        cases = [
            ("a: 1\njust text\n", 2, "expected 'key: value'"),
            ("a:1\n", 1, "expected 'key: value'"),
            ("- item\n", 1, "expected 'key: value'"),
            ("1key: v\n", 1, "expected 'key: value'"),
            ("my key: v\n", 1, "expected 'key: value'"),
            (": v\n", 1, "expected 'key: value'"),
            ("a: 1\n  b: 2\n", 2, "unexpected indentation"),
            ("a:\n    b: 2\n", 2, "unexpected indentation"),
            ("a:\n   b: 2\n", 2, "multiple of 2"),
            ("a:\n\tb: 2\n", 2, "tabs"),
            ("a: 1\nb: 2\na: 3\n", 3, "duplicate key 'a'"),
            ("a:\n  b: 1\n  b: 2\n", 3, "duplicate key 'a.b'"),
            ("a:\nb: 1\na: 2\n", 3, "duplicate key 'a'"),
            ('a: "open\n', 1, "unterminated double-quoted"),
            ("a: 'open\n", 1, "unterminated single-quoted"),
            ('a: "x" y\n', 1, "after closing quote"),
            ("a: 'x'y\n", 1, "after closing quote"),
            ('a: "bad \\q"\n', 1, "invalid escape"),
            ('a: "end\\', 1, "invalid escape"),
            ("a: [1, 2]\n", 1, "unsupported syntax"),
            ("a: {b: 1}\n", 1, "unsupported syntax"),
            ("a: &anchor x\n", 1, "unsupported syntax"),
            ("a: *ref\n", 1, "unsupported syntax"),
            ("a: !!str x\n", 1, "unsupported syntax"),
            ("a: |\n", 1, "unsupported syntax"),
            ("a: - x\n", 1, "unsupported syntax"),
            ("a: x\x00y\n", 1, "control character"),
            ("a: 1\rb: 2\n", 1, "control character"),
        ]
        for text, line, fragment in cases:
            with self.subTest(text=text):
                self.assert_error(text, line, fragment)


if __name__ == "__main__":
    unittest.main()

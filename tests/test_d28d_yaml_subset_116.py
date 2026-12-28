import unittest

from repo_ready.d28d_yaml_subset_116 import Entry, YamlSubsetError, parse, parse_entries

CONFIG = """\
# service config
name: api
port: 8080
debug: false
ratio: 0.75

database:
  host: "db.local"  # quoted
  pool:
    min: 1
    max: 10
  user: 'app'
timeout: ~
"""


class TestParseEntries(unittest.TestCase):
    def test_entries_keep_document_order_and_lines(self) -> None:
        self.assertEqual(
            parse_entries(CONFIG),
            (
                Entry(("name",), "api", 2),
                Entry(("port",), 8080, 3),
                Entry(("debug",), False, 4),
                Entry(("ratio",), 0.75, 5),
                Entry(("database", "host"), "db.local", 8),
                Entry(("database", "pool", "min"), 1, 10),
                Entry(("database", "pool", "max"), 10, 11),
                Entry(("database", "user"), "app", 12),
                Entry(("timeout",), None, 13),
            ),
        )

    def test_empty_and_comment_only_inputs(self) -> None:
        for text in ("", "\n\n", "   \n", "# only\n  # indented comment\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_entries(text), ())
                self.assertEqual(parse(text), {})

    def test_bare_key_without_children_is_none(self) -> None:
        self.assertEqual(
            parse_entries("a:\nb: 1\nc: # nothing\n"),
            (Entry(("a",), None, 1), Entry(("b",), 1, 2), Entry(("c",), None, 3)),
        )

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            parse_entries("a: 1\r\nb:\r\n  c: x\r\n"),
            (Entry(("a",), 1, 1), Entry(("b", "c"), "x", 3)),
        )

    def test_is_deterministic(self) -> None:
        self.assertEqual(parse_entries(CONFIG), parse_entries(CONFIG))

    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"a: 1", ["a: 1"], 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_entries(value)  # type: ignore[arg-type]


class TestParse(unittest.TestCase):
    def test_builds_nested_dicts_in_order(self) -> None:
        result = parse(CONFIG)
        self.assertEqual(
            result,
            {
                "name": "api",
                "port": 8080,
                "debug": False,
                "ratio": 0.75,
                "database": {"host": "db.local", "pool": {"min": 1, "max": 10}, "user": "app"},
                "timeout": None,
            },
        )
        self.assertEqual(list(result), ["name", "port", "debug", "ratio", "database", "timeout"])

    def test_dedent_across_multiple_levels(self) -> None:
        text = "a:\n    b:\n        c: 1\nd: 2\n"
        self.assertEqual(parse(text), {"a": {"b": {"c": 1}}, "d": 2})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(parse("x:\n  id: 1\ny:\n  id: 2\n"), {"x": {"id": 1}, "y": {"id": 2}})

    def test_key_characters(self) -> None:
        self.assertEqual(parse("_a.b-c9: v\n"), {"_a.b-c9": "v"})


class TestScalars(unittest.TestCase):
    def value(self, text: str) -> object:
        return parse(f"k: {text}\n")["k"]

    def test_typed_scalars(self) -> None:
        cases = [
            ("null", None),
            ("~", None),
            ("true", True),
            ("false", False),
            ("0", 0),
            ("-0", 0),
            ("+42", 42),
            ("-17", -17),
            ("1.5", 1.5),
            ("-.5", -0.5),
            ("2.", 2.0),
            ("1e3", 1000.0),
            ("6.02E+23", 6.02e23),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                result = self.value(text)
                self.assertEqual(result, expected)
                self.assertIs(type(result), type(expected))

    def test_plain_strings(self) -> None:
        cases = [
            ("hello world", "hello world"),
            ("007", "007"),
            ("True", "True"),
            ("1e", "1e"),
            ("1.2.3", "1.2.3"),
            ("a#b", "a#b"),
            ("http://x:80/p", "http://x:80/p"),
            ("value  # trailing comment", "value"),
            ("-x", "-x"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(self.value(text), expected)

    def test_quoted_strings(self) -> None:
        cases = [
            ('"true"', "true"),
            ('"12"', "12"),
            ('""', ""),
            ('"a # b"', "a # b"),
            ('"say \\"hi\\""', 'say "hi"'),
            ('"tab\\tnew\\nslash\\\\"', "tab\tnew\nslash\\"),
            ("'it''s'", "it's"),
            ("''", ""),
            ("'no \\n escape'", "no \\n escape"),
            ('"x"  # comment', "x"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(self.value(text), expected)


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_entries(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(fragment, ctx.exception.message)
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_structural_errors(self) -> None:
        cases = [
            ("just text\n", 1, "expected 'key: value'"),
            ("a: 1\n: 2\n", 2, "expected 'key: value'"),
            ("9key: 1\n", 1, "expected 'key: value'"),
            ("a:1\n", 1, "space after ':'"),
            ("a: 1\n  b: 2\n", 2, "unexpected indentation"),
            ("a:\n    b: 1\n  c: 2\n", 3, "dedent"),
            ("a:\n\tb: 1\n", 2, "spaces only"),
            ("a: 1\na: 2\n", 2, "duplicate key 'a'"),
            ("x:\n  a: 1\n  a: 2\n", 3, "duplicate key 'a'"),
            ("a: 1\n- item\n", 2, "expected 'key: value'"),
        ]
        for text, line, fragment in cases:
            with self.subTest(text=text):
                self.assertSyntaxError(text, line, fragment)

    def test_scalar_errors(self) -> None:
        cases = [
            ('"open', "unterminated double-quoted"),
            ("'open", "unterminated single-quoted"),
            ('"bad \\x"', "unknown escape"),
            ('"a" b', "after closing quote"),
            ('"a"# c', "after closing quote"),
            ("[1, 2]", "unsupported syntax"),
            ("{a: 1}", "unsupported syntax"),
            ("- item", "unsupported syntax"),
            ("&anchor", "unsupported syntax"),
            ("|", "unsupported syntax"),
        ]
        for value, fragment in cases:
            with self.subTest(value=value):
                self.assertSyntaxError(f"ok: 1\nk: {value}\n", 2, fragment)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(YamlSubsetError, ValueError))


if __name__ == "__main__":
    unittest.main()

import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_156 import (
    ConfigEntry,
    YamlSubsetError,
    parse_config,
    parse_entries,
)

CONFIG = """\
# service config
name: api
server:
  host: 0.0.0.0
  port: 8080
  tls:
    enabled: true  # inline comment
    cert: "/etc/cert.pem"

debug: false
ratio: 0.75
"""


class TestParseConfig(unittest.TestCase):
    def test_nested_document(self) -> None:
        self.assertEqual(
            parse_config(CONFIG),
            {
                "name": "api",
                "server": {
                    "host": "0.0.0.0",
                    "port": 8080,
                    "tls": {"enabled": True, "cert": "/etc/cert.pem"},
                },
                "debug": False,
                "ratio": 0.75,
            },
        )

    def test_preserves_document_order(self) -> None:
        result = parse_config("b: 1\na: 2\nc:\n  z: 3\n  y: 4\n")
        self.assertEqual(list(result), ["b", "a", "c"])
        self.assertEqual(list(result["c"]), ["z", "y"])

    def test_is_deterministic(self) -> None:
        self.assertEqual(parse_config(CONFIG), parse_config(CONFIG))
        self.assertEqual(parse_entries(CONFIG), parse_entries(CONFIG))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n", "# only a comment\n", "\t\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_config(text), {})
                self.assertEqual(parse_entries(text), ())

    def test_key_without_children_is_null(self) -> None:
        self.assertEqual(parse_config("a:\nb: 1\nc: # note\n"), {"a": None, "b": 1, "c": None})

    def test_dedent_returns_to_outer_level(self) -> None:
        text = "a:\n  b:\n    c: 1\n  d: 2\ne: 3\n"
        self.assertEqual(parse_config(text), {"a": {"b": {"c": 1}, "d": 2}, "e": 3})

    def test_any_consistent_indent_width(self) -> None:
        self.assertEqual(parse_config("a:\n    b: 1\n    c: 2\n"), {"a": {"b": 1, "c": 2}})

    def test_crlf_and_bom(self) -> None:
        text = chr(0xFEFF) + "a:\r\n  b: 1\r\nc: x\r\n"
        self.assertEqual(parse_config(text), {"a": {"b": 1}, "c": "x"})

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(parse_config("a:\n  id: 1\nb:\n  id: 2\n"), {"a": {"id": 1}, "b": {"id": 2}})


class TestScalars(unittest.TestCase):
    def value(self, raw: str):
        return parse_config(f"k: {raw}\n")["k"]

    def assertScalar(self, raw: str, expected) -> None:
        actual = self.value(raw)
        self.assertEqual(actual, expected)
        self.assertIs(type(actual), type(expected))

    def test_null_and_bool(self) -> None:
        self.assertIsNone(self.value("null"))
        self.assertIsNone(self.value("~"))
        self.assertScalar("true", True)
        self.assertScalar("false", False)
        self.assertScalar("True", "True")
        self.assertScalar("yes", "yes")

    def test_integers(self) -> None:
        cases = {"0": 0, "-0": 0, "+7": 7, "-42": -42, "9" * 40: int("9" * 40)}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertScalar(raw, expected)

    def test_non_canonical_numbers_stay_strings(self) -> None:
        for raw in ("007", "1_000", "0x1F", "1.", ".5", "1.2.3", "inf", "nan"):
            with self.subTest(raw=raw):
                self.assertScalar(raw, raw)

    def test_floats(self) -> None:
        cases = {"3.14": 3.14, "-0.5": -0.5, "1e3": 1000.0, "2.5E-2": 0.025, "+1.0": 1.0}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertScalar(raw, expected)

    def test_plain_strings(self) -> None:
        self.assertScalar("hello world", "hello world")
        self.assertScalar("http://example.com:80/x", "http://example.com:80/x")
        self.assertScalar("a#b", "a#b")
        self.assertScalar("value   # trailing", "value")

    def test_double_quoted(self) -> None:
        self.assertScalar('"42"', "42")
        self.assertScalar('"true"', "true")
        self.assertScalar('""', "")
        self.assertScalar('"a\\nb\\t\\"c\\"\\\\"', 'a\nb\t"c"\\')
        self.assertScalar('"# not a comment"  # comment', "# not a comment")
        self.assertScalar('"x: y"', "x: y")

    def test_single_quoted(self) -> None:
        self.assertScalar("'null'", "null")
        self.assertScalar("''", "")
        self.assertScalar("'it''s'", "it's")
        self.assertScalar("'a\\n'", "a\\n")


class TestParseEntries(unittest.TestCase):
    def test_entries_have_paths_and_lines(self) -> None:
        entries = parse_entries(CONFIG)
        self.assertEqual(
            [(entry.key, entry.value, entry.line) for entry in entries],
            [
                ("name", "api", 2),
                ("server.host", "0.0.0.0", 4),
                ("server.port", 8080, 5),
                ("server.tls.enabled", True, 7),
                ("server.tls.cert", "/etc/cert.pem", 8),
                ("debug", False, 10),
                ("ratio", 0.75, 11),
            ],
        )
        self.assertEqual(entries[3].path, ("server", "tls", "enabled"))

    def test_null_header_entries_keep_their_line(self) -> None:
        self.assertEqual(
            parse_entries("a:\n\nb:\n  c:\n"),
            (ConfigEntry(("a",), None, 1), ConfigEntry(("b", "c"), None, 4)),
        )

    def test_entries_are_frozen(self) -> None:
        entry = parse_entries("a: 1\n")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = 2  # type: ignore[misc]


class TestErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_entries(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(fragment, ctx.exception.reason)
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_entries(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    parse_config(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(YamlSubsetError, ValueError))

    def test_malformed_lines(self) -> None:
        cases = [
            ("just text\n", 1, "expected 'key: value'"),
            ("a: 1\nkey:value\n", 2, "space after ':'"),
            ("1abc: x\n", 1, "invalid key"),
            ("bad key: x\n", 1, "invalid key"),
            (": x\n", 1, "invalid key"),
            ("a.b: x\n", 1, "invalid key"),
            ("- item\n", 1, "sequences"),
            ("a:\n  -\n", 2, "sequences"),
            ("a: b: c\n", 1, "new line"),
            ("a: b:\n", 1, "new line"),
        ]
        for text, line, fragment in cases:
            with self.subTest(text=text):
                self.assertSyntaxError(text, line, fragment)

    def test_unsupported_syntax(self) -> None:
        for raw in ("[1, 2]", "{a: 1}", "&anchor", "*alias", "!tag x", "|", ">", "@x", "`x`"):
            with self.subTest(raw=raw):
                self.assertSyntaxError(f"ok: 1\nk: {raw}\n", 2, "unsupported syntax")

    def test_indentation_errors(self) -> None:
        self.assertSyntaxError("a: 1\n  b: 2\n", 2, "unexpected indentation")
        self.assertSyntaxError("a:\n    b: 1\n  c: 2\n", 3, "does not match")
        self.assertSyntaxError("a:\n\tb: 1\n", 2, "spaces only")
        self.assertSyntaxError("a:\n  b: 1\n    c: 2\n", 3, "unexpected indentation")

    def test_duplicate_keys(self) -> None:
        self.assertSyntaxError("a: 1\nb: 2\na: 3\n", 3, "duplicate key 'a' (first defined on line 1)")
        self.assertSyntaxError("s:\n  x: 1\n  x: 2\n", 3, "duplicate key 's.x'")
        self.assertSyntaxError("s:\n  x: 1\ns: 2\n", 3, "duplicate key 's'")

    def test_quoted_string_errors(self) -> None:
        self.assertSyntaxError('k: "open\n', 1, "unterminated double-quoted")
        self.assertSyntaxError("k: 'open\n", 1, "unterminated single-quoted")
        self.assertSyntaxError('k: "a\\"\n', 1, "unterminated double-quoted")
        self.assertSyntaxError('k: "\\q"\n', 1, "unsupported escape sequence '\\q'")
        self.assertSyntaxError('k: "a" b\n', 1, "after quoted string")
        self.assertSyntaxError("k: 'a'# c\n", 1, "after quoted string")

    def test_float_out_of_range(self) -> None:
        self.assertSyntaxError("k: 1e999\n", 1, "float out of range")

    def test_line_numbers_count_blank_and_comment_lines(self) -> None:
        self.assertSyntaxError("# c\n\na: 1\n\n  # c\nbroken\n", 6, "expected 'key: value'")


if __name__ == "__main__":
    unittest.main()

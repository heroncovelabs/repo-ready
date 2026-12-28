import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_146 import (
    ConfigDocument,
    ConfigEntry,
    YamlSubsetError,
    parse_yaml_subset,
)

NESTED = """\
# service config
name: api
server:
  host: localhost
  port: 8080
  tls:
    enabled: true
    cert: ~
debug: false
"""


class TestHappyPath(unittest.TestCase):
    def test_flat_mapping(self) -> None:
        doc = parse_yaml_subset("a: 1\nb: two\n")
        self.assertEqual(doc.data, {"a": 1, "b": "two"})
        self.assertEqual(
            doc.entries,
            (ConfigEntry(("a",), 1, 1), ConfigEntry(("b",), "two", 2)),
        )

    def test_nested_mapping(self) -> None:
        doc = parse_yaml_subset(NESTED)
        self.assertEqual(
            doc.data,
            {
                "name": "api",
                "server": {
                    "host": "localhost",
                    "port": 8080,
                    "tls": {"enabled": True, "cert": None},
                },
                "debug": False,
            },
        )
        self.assertEqual(
            [(e.dotted_key, e.value, e.line) for e in doc.entries],
            [
                ("name", "api", 2),
                ("server.host", "localhost", 4),
                ("server.port", 8080, 5),
                ("server.tls.enabled", True, 7),
                ("server.tls.cert", None, 8),
                ("debug", False, 9),
            ],
        )

    def test_lookup(self) -> None:
        doc = parse_yaml_subset(NESTED)
        self.assertEqual(doc.lookup("server.tls.enabled"), True)
        self.assertEqual(doc.lookup("server.tls"), {"enabled": True, "cert": None})
        with self.assertRaises(KeyError):
            doc.lookup("server.missing")
        with self.assertRaises(KeyError):
            doc.lookup("name.inner")
        with self.assertRaises(ValueError):
            doc.lookup("")

    def test_typed_scalars(self) -> None:
        cases = {
            "null": None,
            "~": None,
            "true": True,
            "false": False,
            "0": 0,
            "-17": -17,
            "+3": 3,
            "3.25": 3.25,
            "-0.5": -0.5,
            "1.5e3": 1500.0,
            "007": "007",
            "True": "True",
            "1.": "1.",
            "hello world": "hello world",
            "http://example.com:8080/x": "http://example.com:8080/x",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                value = parse_yaml_subset(f"k: {raw}").data["k"]
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_quoted_strings(self) -> None:
        cases = {
            '"42"': "42",
            "'true'": "true",
            '""': "",
            "''": "",
            '"a # b"': "a # b",
            r'"tab\there \"q\" back\\slash\n"': 'tab\there "q" back\\slash\n',
            "'it''s'": "it's",
            '"x"  # note': "x",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_yaml_subset(f"k: {raw}").data["k"], expected)

    def test_comments_and_blank_lines(self) -> None:
        doc = parse_yaml_subset("\n# top\n  # indented comment\na: 1 # trailing\nb: x#y\nc: # none\n\n")
        self.assertEqual(doc.data, {"a": 1, "b": "x#y", "c": None})
        self.assertEqual([e.line for e in doc.entries], [4, 5, 6])

    def test_empty_key_value_is_none(self) -> None:
        doc = parse_yaml_subset("a:\nb:\n  c:\n")
        self.assertEqual(doc.data, {"a": None, "b": {"c": None}})
        self.assertEqual(
            doc.entries,
            (ConfigEntry(("a",), None, 1), ConfigEntry(("b", "c"), None, 3)),
        )

    def test_dedent_multiple_levels(self) -> None:
        doc = parse_yaml_subset("a:\n  b:\n    c:\n      d: 1\ne: 2\n")
        self.assertEqual(doc.data, {"a": {"b": {"c": {"d": 1}}}, "e": 2})

    def test_crlf_line_endings(self) -> None:
        doc = parse_yaml_subset("a: 1\r\nb:\r\n  c: x\r\n")
        self.assertEqual(doc.data, {"a": 1, "b": {"c": "x"}})

    def test_key_characters(self) -> None:
        doc = parse_yaml_subset("_a-b_9: v\nkey : spaced\n")
        self.assertEqual(doc.data, {"_a-b_9": "v", "key": "spaced"})


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n"):
            with self.subTest(text=text):
                doc = parse_yaml_subset(text)
                self.assertEqual(doc, ConfigDocument({}, ()))

    def test_no_trailing_newline(self) -> None:
        self.assertEqual(parse_yaml_subset("a:\n  b: 1").data, {"a": {"b": 1}})
        self.assertEqual(parse_yaml_subset("a:").data, {"a": None})

    def test_large_integer_boundary(self) -> None:
        big = 2**63
        self.assertEqual(parse_yaml_subset(f"n: {big}\nm: -{big}").data, {"n": big, "m": -big})

    def test_order_is_preserved_and_deterministic(self) -> None:
        text = "z: 1\na: 2\nm:\n  y: 3\n  b: 4\n"
        first = parse_yaml_subset(text)
        self.assertEqual(list(first.data), ["z", "a", "m"])
        self.assertEqual(list(first.data["m"]), ["y", "b"])
        self.assertEqual(first, parse_yaml_subset(text))

    def test_same_key_in_different_mappings(self) -> None:
        doc = parse_yaml_subset("a:\n  x: 1\nb:\n  x: 2\n")
        self.assertEqual(doc.data, {"a": {"x": 1}, "b": {"x": 2}})

    def test_results_are_frozen(self) -> None:
        doc = parse_yaml_subset("a: 1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries[0].value = 2  # type: ignore[misc]


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_yaml_subset(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.message, message)
        self.assertEqual(str(ctx.exception), f"line {line}: {message}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_yaml_subset(bad)  # type: ignore[arg-type]

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text\n", 2, "expected 'key: value'")

    def test_sequence_item_rejected(self) -> None:
        self.assert_error("items:\n  - one\n", 2, "expected 'key: value'")

    def test_empty_key(self) -> None:
        self.assert_error(": value", 1, "empty key")

    def test_invalid_key(self) -> None:
        self.assert_error("9lives: 1", 1, "invalid key '9lives'")
        self.assert_error("a b: 1", 1, "invalid key 'a b'")
        self.assert_error("'q': 1", 1, "invalid key \"'q'\"")

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1", 1, "expected a space after ':'")

    def test_duplicate_keys(self) -> None:
        self.assert_error("a: 1\na: 2", 2, "duplicate key 'a'")
        self.assert_error("a:\nb: 1\na: 3", 3, "duplicate key 'a'")
        self.assert_error("a:\n  x: 1\na: 2", 3, "duplicate key 'a'")
        self.assert_error("a:\n  x: 1\n  x: 2", 3, "duplicate key 'x'")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1", 2, "indentation must use spaces only")
        self.assert_error("a:\n  \tb: 1", 2, "indentation must use spaces only")

    def test_odd_indentation(self) -> None:
        self.assert_error("a:\n   b: 1", 2, "indentation must be a multiple of 2 spaces")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("a: 1\n  b: 2", 2, "unexpected indentation")
        self.assert_error("a:\n    b: 2", 2, "unexpected indentation")
        self.assert_error("  a: 1", 1, "unexpected indentation")

    def test_unterminated_strings(self) -> None:
        self.assert_error('a: "open', 1, "unterminated double-quoted string")
        self.assert_error('a: "ends\\"', 1, "unterminated double-quoted string")
        self.assert_error("a: 'open", 1, "unterminated single-quoted string")

    def test_invalid_escape(self) -> None:
        self.assert_error(r'a: "\x41"', 1, "invalid escape sequence '\\x'")

    def test_trailing_after_quote(self) -> None:
        self.assert_error('a: "x" y', 1, "unexpected characters after quoted string")
        self.assert_error('a: "x"# c', 1, "unexpected characters after quoted string")
        self.assert_error("a: 'x'y", 1, "unexpected characters after quoted string")

    def test_unsupported_syntax(self) -> None:
        for value in ("[1, 2]", "{a: 1}", "|", ">", "&anchor", "*ref", "!tag x"):
            with self.subTest(value=value):
                self.assert_error(f"a: {value}", 1, f"unsupported value syntax {value[0]!r}")

    def test_error_reports_first_bad_line(self) -> None:
        self.assert_error("a: 1\n\n# c\nb: 'x\nc d: 2", 4, "unterminated single-quoted string")


if __name__ == "__main__":
    unittest.main()

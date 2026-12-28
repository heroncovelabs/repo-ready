import math
import unittest

from repo_ready.d28d_yaml_subset_066 import (
    YamlDocument,
    YamlSubsetError,
    parse_yaml_subset,
)

class TestYamlSubset(unittest.TestCase):
    def test_empty_documents(self) -> None:
        for text in ("", "  \n \n", "# first\r\n  # second\r\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_yaml_subset(text), YamlDocument({}, {}))

    def test_nested_mappings_and_source_order(self) -> None:
        text = (
            "# configuration\n"
            "z: 1\n"
            "build:\n"
            "   # comment indentation is ignored\n"
            "  flags:\n"
            "     enabled: true\n"
            "\n"
            "  mode: release\n"
            "  empty: # no children\n"
            "a: null"
        )
        document = parse_yaml_subset(text)
        self.assertEqual(
            document.data,
            {
                "z": 1,
                "build": {"flags": {"enabled": True}, "mode": "release", "empty": {}},
                "a": None,
            },
        )
        self.assertEqual(list(document.data), ["z", "build", "a"])
        self.assertEqual(list(document.data["build"]), ["flags", "mode", "empty"])
        self.assertEqual(
            list(document.line_numbers.items()),
            [
                (("z",), 2),
                (("build",), 3),
                (("build", "flags"), 5),
                (("build", "flags", "enabled"), 6),
                (("build", "mode"), 8),
                (("build", "empty"), 9),
                (("a",), 10),
            ],
        )
        self.assertEqual(parse_yaml_subset(text), document)

    def test_same_key_in_different_scopes_and_literal_dots(self) -> None:
        document = parse_yaml_subset(
            "nested.key: root\r\n"
            "nested:\r\n"
            " key: child\r\n"
            "other:\r\n"
            "    key: another\r\n"
        )
        self.assertEqual(
            document.data,
            {"nested.key": "root", "nested": {"key": "child"}, "other": {"key": "another"}},
        )
        self.assertEqual(document.line_numbers[("nested.key",)], 1)
        self.assertEqual(document.line_numbers[("nested", "key")], 3)
        self.assertEqual(document.line_numbers[("other", "key")], 5)

    def test_scalar_types(self) -> None:
        cases = (
            ("TRUE", True),
            ("false", False),
            ("Null", None),
            ("~", None),
            ("yes", "yes"),
            ("0", 0),
            ("+42", 42),
            ("-9223372036854775808", -(2**63)),
            ("18446744073709551615", 2**64 - 1),
            ("007", "007"),
            ("0x10", "0x10"),
            ("1.", 1.0),
            ("+.5", 0.5),
            ("-2.75", -2.75),
            ("1e3", 1000.0),
            ("1.5E-2", 0.015),
            ("1.7976931348623157e308", float.fromhex("0x1.fffffffffffffp1023")),
            ("5e-324", float.fromhex("0x0.0000000000001p-1022")),
            ('"true"', "true"),
            ("'42'", "42"),
            ('""', ""),
            ("''", ""),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                actual = parse_yaml_subset(f"key: {source}").data["key"]
                self.assertIs(type(actual), type(expected))
                self.assertEqual(actual, expected)

    def test_signed_zero_and_integer_digit_limit(self) -> None:
        document = parse_yaml_subset("zero: -0.0\nbig: -" + "9" * 640)
        self.assertEqual(math.copysign(1.0, document.data["zero"]), -1.0)
        self.assertEqual(document.data["big"], -(10**640 - 1))
        with self.assertRaisesRegex(YamlSubsetError, "integer exceeds 640 digits"):
            parse_yaml_subset("big: +" + "9" * 641)

    def test_comments_and_quoting(self) -> None:
        document = parse_yaml_subset(
            'double: "a\\n\\t\\u2603 \\"#\\"" # discarded\n'
            "single: 'it''s # literal: text' # discarded\n"
            "url: https://example.test/a#part # discarded\n"
            "plain : words with spaces   # discarded\n"
            "hash: '#'\n"
            "literal: '[not a sequence]'\n"
        )
        self.assertEqual(
            document.data,
            {
                "double": 'a\n\t☃ "#"',
                "single": "it's # literal: text",
                "url": "https://example.test/a#part",
                "plain": "words with spaces",
                "hash": "#",
                "literal": "[not a sequence]",
            },
        )

    def test_empty_mapping_is_not_null(self) -> None:
        document = parse_yaml_subset("map: # empty\nnull_value: null\nlast:")
        self.assertEqual(document.data, {"map": {}, "null_value": None, "last": {}})
        self.assertEqual(document.line_numbers[("last",)], 3)

    def test_rejects_non_string_inputs(self) -> None:
        for value in (None, b"key: value", 1, True, {}, ["key: value"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "text must be a string"):
                    parse_yaml_subset(value)

    def assert_syntax_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(YamlSubsetError) as caught:
            parse_yaml_subset(text)
        error = caught.exception
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.line, line)
        self.assertIn(message, error.message)
        self.assertEqual(str(error), f"line {line}: {error.message}")

    def test_invalid_records(self) -> None:
        for record in ("key", ": value", "bad key: value", "é: value", "'key': value"):
            with self.subTest(record=record):
                self.assert_syntax_error(f"# header\n\n{record}", 3, "valid mapping key")
        self.assert_syntax_error("key:value", 1, "space after ':'")
        self.assert_syntax_error("key:#comment", 1, "space after ':'")

    def test_indentation_errors(self) -> None:
        cases = (
            ("  key: value", 1, "unexpected indentation"),
            ("key: value\n # comment\n  child: 1", 3, "unexpected indentation"),
            ("root:\n  first: 1\n   second: 2", 3, "unexpected indentation"),
            ("root:\n    first: 1\n  second: 2", 3, "does not match"),
            ("root:\n  first:\n    inner: 1\n   second: 2", 4, "does not match"),
        )
        for text, line, message in cases:
            with self.subTest(text=text):
                self.assert_syntax_error(text, line, message)

    def test_duplicate_keys(self) -> None:
        self.assert_syntax_error("key: 1\nkey: 1", 2, "duplicate key 'key'")
        self.assert_syntax_error("root:\n  key: 1\n  key:", 3, "duplicate key 'key'")
        self.assert_syntax_error("root:\n  child: 1\nroot: null", 3, "duplicate key 'root'")

    def test_control_characters(self) -> None:
        for record in ("\tkey: 1", "key: a\tb", "  # \t", "key: a\rb", "key: \x00", "key: \x7f"):
            with self.subTest(record=record):
                self.assert_syntax_error(f"ok: 1\n{record}", 2, "ASCII control characters")

    def test_malformed_quoted_strings(self) -> None:
        cases = (
            ('"unterminated', "invalid double-quoted"),
            ('"bad\\q"', "invalid double-quoted"),
            ("'unterminated", "unterminated single-quoted"),
            ("'cannot\\'escape'", "unexpected text"),
            ('"closed" extra', "unexpected text"),
            ("'closed'#comment", "unexpected text"),
        )
        for value, message in cases:
            with self.subTest(value=value):
                self.assert_syntax_error(f"key: {value}", 1, message)

    def test_unsupported_yaml_and_nonfinite_numbers(self) -> None:
        for value in (
            "[1, 2]", "{a: 1}", "*ref", "&anchor text", "!tag text",
            "|", ">", "- item", "? key", "child: value", "child:",
        ):
            with self.subTest(value=value):
                self.assert_syntax_error(f"key: {value}", 1, "unsupported plain value")
        for value in ("1e309", "-1e309", ".Inf", "-.inf", ".NaN"):
            with self.subTest(value=value):
                self.assert_syntax_error(f"key: {value}", 1, "float must be finite")
        for record in ("- item", "---", "..."):
            with self.subTest(record=record):
                self.assert_syntax_error(record, 1, "valid mapping key")

if __name__ == "__main__":
    unittest.main()

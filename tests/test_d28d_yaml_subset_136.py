import math
import unittest

from repo_ready.d28d_yaml_subset_136 import (
    Entry,
    ParseResult,
    YamlSubsetError,
    loads,
    parse,
    parse_scalar,
)

CONFIG = """\
# service config
name: repo-ready
version: 3
debug: false
ratio: 0.25

server:
  host: "127.0.0.1"
  port: 8080  # default
  tls:
    enabled: true
    cert: ~
owner: 'O''Brien'
"""


class ParseHappyPathTests(unittest.TestCase):
    def test_nested_document(self):
        self.assertEqual(
            loads(CONFIG),
            {
                "name": "repo-ready",
                "version": 3,
                "debug": False,
                "ratio": 0.25,
                "server": {
                    "host": "127.0.0.1",
                    "port": 8080,
                    "tls": {"enabled": True, "cert": None},
                },
                "owner": "O'Brien",
            },
        )

    def test_key_order_follows_source(self):
        data = loads("zeta: 1\nalpha: 2\nmid:\n  b: 1\n  a: 2\n")
        self.assertEqual(list(data), ["zeta", "alpha", "mid"])
        self.assertEqual(list(data["mid"]), ["b", "a"])

    def test_entries_have_paths_and_line_numbers(self):
        result = parse(CONFIG)
        self.assertIsInstance(result, ParseResult)
        self.assertEqual(
            [(e.dotted, e.line, e.is_mapping) for e in result.entries],
            [
                ("name", 2, False),
                ("version", 3, False),
                ("debug", 4, False),
                ("ratio", 5, False),
                ("server", 7, True),
                ("server.host", 8, False),
                ("server.port", 9, False),
                ("server.tls", 10, True),
                ("server.tls.enabled", 11, False),
                ("server.tls.cert", 12, False),
                ("owner", 13, False),
            ],
        )
        self.assertEqual(result.entries[6], Entry(("server", "port"), 8080, 9))
        self.assertEqual(result.entries[6].key, "port")

    def test_get_dotted_path(self):
        result = parse(CONFIG)
        self.assertEqual(result.get("server.tls.enabled"), True)
        self.assertEqual(result.get("server.tls"), {"enabled": True, "cert": None})
        for missing in ("server.nope", "name.extra", "", "server..port"):
            with self.subTest(missing=missing), self.assertRaises(KeyError):
                result.get(missing)

    def test_parse_is_deterministic(self):
        self.assertEqual(parse(CONFIG), parse(CONFIG))

    def test_dedent_returns_to_outer_level(self):
        text = "a:\n  b:\n    c: 1\nd: 2\ne:\n  f: 3\n"
        self.assertEqual(loads(text), {"a": {"b": {"c": 1}}, "d": 2, "e": {"f": 3}})

    def test_same_key_in_different_mappings(self):
        self.assertEqual(loads("a:\n  x: 1\nb:\n  x: 2\n"), {"a": {"x": 1}, "b": {"x": 2}})

    def test_value_containing_colon(self):
        self.assertEqual(loads("url: http://example.com:80/x\n"), {"url": "http://example.com:80/x"})


class EdgeCaseTests(unittest.TestCase):
    def test_empty_and_comment_only_inputs(self):
        for text in ("", "\n\n", "   \n", "# only\n  # indented comment\n"):
            with self.subTest(text=text):
                result = parse(text)
                self.assertEqual(result.data, {})
                self.assertEqual(result.entries, ())

    def test_key_without_block_is_null(self):
        result = parse("a:\nb: 1\nc:  # note\n")
        self.assertEqual(result.data, {"a": None, "b": 1, "c": None})
        self.assertFalse(result.entries[0].is_mapping)

    def test_trailing_key_without_block_is_null(self):
        self.assertEqual(loads("a:\n  b:\n"), {"a": {"b": None}})

    def test_crlf_bom_and_no_trailing_newline(self):
        text = chr(0xFEFF) + "a: 1\r\nb:\r\n  c: x"
        self.assertEqual(loads(text), {"a": 1, "b": {"c": "x"}})

    def test_blank_and_comment_lines_inside_block(self):
        text = "a:\n\n  # comment\n  b: 1\n"
        result = parse(text)
        self.assertEqual(result.data, {"a": {"b": 1}})
        self.assertEqual(result.entries[1].line, 4)

    def test_trailing_whitespace_is_ignored(self):
        self.assertEqual(loads("a: 1   \nb: text  \n"), {"a": 1, "b": "text"})


class ParseScalarTests(unittest.TestCase):
    def test_typed_scalars(self):
        cases = {
            "": None,
            "null": None,
            "~": None,
            "true": True,
            "false": False,
            "0": 0,
            "-7": -7,
            "+12": 12,
            "1.5": 1.5,
            "-.5": -0.5,
            "2.": 2.0,
            "1e3": 1000.0,
            "6.02E-2": 0.0602,
            "007": "007",
            ".": ".",
            "hello world": "hello world",
            "True": "True",
            "NULL": "NULL",
            "a#b": "a#b",
            "1.2.3": "1.2.3",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                value = parse_scalar(raw)
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_large_integer_boundary(self):
        big = str(2**63)
        self.assertEqual(parse_scalar(big), 2**63)
        self.assertEqual(parse_scalar("-" + big), -(2**63))

    def test_float_overflow_is_inf(self):
        self.assertTrue(math.isinf(parse_scalar("1e999")))

    def test_quoted_strings(self):
        cases = {
            '""': "",
            "''": "",
            '"true"': "true",
            "'42'": "42",
            '"a # b"': "a # b",
            '"tab\\tnl\\n\\"q\\" \\\\"': 'tab\tnl\n"q" \\',
            "'it''s'": "it's",
            "'back\\slash'": "back\\slash",
            '"x"  # comment': "x",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_scalar(raw), expected)

    def test_inline_comment_stripped(self):
        self.assertEqual(parse_scalar(" 5 # five"), 5)
        self.assertIsNone(parse_scalar("  # nothing"))

    def test_scalar_errors_carry_line(self):
        cases = {
            '"open': "unterminated double-quoted string",
            '"open\\': "unterminated double-quoted string",
            "'open": "unterminated single-quoted string",
            '"bad \\q"': "unknown escape sequence",
            '"x" y': "unexpected text after closing quote",
            "[1, 2]": "unsupported YAML syntax",
            "{a: 1}": "unsupported YAML syntax",
            "- item": "unsupported YAML syntax",
            "-": "unsupported YAML syntax",
            "&anchor": "unsupported YAML syntax",
            "|": "unsupported YAML syntax",
        }
        for raw, message in cases.items():
            with self.subTest(raw=raw):
                with self.assertRaises(YamlSubsetError) as ctx:
                    parse_scalar(raw, 9)
                self.assertIn(message, ctx.exception.message)
                self.assertEqual(ctx.exception.line, 9)
                self.assertTrue(str(ctx.exception).startswith("line 9: "))

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            parse_scalar(5)  # type: ignore[arg-type]
        for line in (-1, True, 1.0, "1"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_scalar("x", line)  # type: ignore[arg-type]


class SyntaxErrorTests(unittest.TestCase):
    def assert_error(self, text, line, message):
        with self.assertRaises(YamlSubsetError) as ctx:
            parse(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIn(message, ctx.exception.message)
        self.assertEqual(str(ctx.exception), f"line {line}: {ctx.exception.message}")

    def test_missing_colon(self):
        self.assert_error("a: 1\njust text\n", 2, "expected 'key: value'")

    def test_missing_space_after_colon(self):
        self.assert_error("a:1\n", 1, "expected a space after ':'")

    def test_invalid_keys(self):
        for line in (": 1", "1a: 1", "has space: 1", '"q": 1', "-x: 1"):
            with self.subTest(line=line):
                self.assert_error(f"ok: 1\n{line}\n", 2, "invalid key")

    def test_duplicate_keys(self):
        self.assert_error("a: 1\nb: 2\na: 3\n", 3, "duplicate key 'a'")
        self.assert_error("s:\n  x: 1\n  x: 2\n", 3, "duplicate key 's.x'")

    def test_duplicate_of_null_key_with_block(self):
        self.assert_error("a:\na:\n  b: 1\n", 2, "duplicate key 'a'")

    def test_tab_indentation(self):
        self.assert_error("a:\n\tb: 1\n", 2, "tabs are not allowed")
        self.assert_error("a:\n  \tb: 1\n", 2, "tabs are not allowed")

    def test_odd_indentation(self):
        self.assert_error("a:\n   b: 1\n", 2, "multiple of 2")

    def test_unexpected_indentation(self):
        self.assert_error("a: 1\n  b: 2\n", 2, "unexpected indentation")
        self.assert_error("  a: 1\n", 1, "unexpected indentation")
        self.assert_error("a:\n    b: 1\n", 2, "unexpected indentation")
        self.assert_error("a:\n  b: 1\nc:\n  d:\n      e: 1\n", 5, "unexpected indentation")

    def test_scalar_error_reports_document_line(self):
        self.assert_error("a: 1\n\n# c\nb: 'oops\n", 4, "unterminated single-quoted string")

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(YamlSubsetError, ValueError))
        self.assertEqual(str(YamlSubsetError("boom")), "boom")

    def test_non_string_input(self):
        for bad in (None, b"a: 1", 42, ["a: 1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

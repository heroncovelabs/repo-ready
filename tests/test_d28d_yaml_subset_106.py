import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_106 import (
    ConfigEntry,
    ParsedConfig,
    YamlSubsetError,
    parse_config,
)


class TestHappyPaths(unittest.TestCase):
    def test_flat_typed_scalars(self) -> None:
        text = "\n".join(
            [
                "name: demo",
                "port: 8080",
                "ratio: 0.25",
                "big: -1.5e3",
                "debug: true",
                "verbose: false",
                "empty: null",
                "tilde: ~",
            ]
        )
        self.assertEqual(
            parse_config(text).data,
            {
                "name": "demo",
                "port": 8080,
                "ratio": 0.25,
                "big": -1500.0,
                "debug": True,
                "verbose": False,
                "empty": None,
                "tilde": None,
            },
        )

    def test_scalar_types_are_exact(self) -> None:
        data = parse_config("i: 3\nf: 3.0\nb: true\n").data
        self.assertIs(type(data["i"]), int)
        self.assertIs(type(data["f"]), float)
        self.assertIs(data["b"], True)

    def test_nested_mappings_with_line_numbers(self) -> None:
        text = "server:\n  host: localhost\n  tls:\n    enabled: true\nmode: prod\n"
        parsed = parse_config(text)
        self.assertEqual(
            parsed.data,
            {"server": {"host": "localhost", "tls": {"enabled": True}}, "mode": "prod"},
        )
        self.assertEqual(
            parsed.entries,
            (
                ConfigEntry(("server", "host"), "localhost", 2),
                ConfigEntry(("server", "tls", "enabled"), True, 4),
                ConfigEntry(("mode",), "prod", 5),
            ),
        )
        self.assertEqual([e.key for e in parsed.entries], ["server.host", "server.tls.enabled", "mode"])

    def test_dedent_multiple_levels(self) -> None:
        text = "a:\n    b:\n        c: 1\nd: 2\n"
        self.assertEqual(parse_config(text).data, {"a": {"b": {"c": 1}}, "d": 2})

    def test_key_without_block_is_null(self) -> None:
        parsed = parse_config("a:\nb: 1\nc:")
        self.assertEqual(parsed.data, {"a": None, "b": 1, "c": None})
        self.assertEqual(
            parsed.entries,
            (ConfigEntry(("a",), None, 1), ConfigEntry(("b",), 1, 2), ConfigEntry(("c",), None, 3)),
        )

    def test_comments_and_blank_lines(self) -> None:
        text = "# header\n\nkey: value # trailing\n   \n  # indented comment\nother: x#y\nnone: # only comment\n"
        parsed = parse_config(text)
        self.assertEqual(parsed.data, {"key": "value", "other": "x#y", "none": None})
        self.assertEqual([e.line for e in parsed.entries], [3, 6, 7])

    def test_quoted_strings(self) -> None:
        text = "\n".join(
            [
                'a: "true"',
                "b: '42'",
                r'c: "tab\there \"q\" back\\slash\nnl"',
                "d: 'it''s # not a comment'",
                'e: ""  # empty string',
                "f: 'x: y'",
            ]
        )
        self.assertEqual(
            parse_config(text).data,
            {
                "a": "true",
                "b": "42",
                "c": 'tab\there "q" back\\slash\nnl',
                "d": "it's # not a comment",
                "e": "",
                "f": "x: y",
            },
        )

    def test_plain_strings_not_coerced(self) -> None:
        text = "a: True\nb: 007\nc: 1.\nd: .5\ne: 1_000\nf: hello world\ng: -x\nh: http://x:80/p"
        self.assertEqual(
            parse_config(text).data,
            {
                "a": "True",
                "b": "007",
                "c": "1.",
                "d": ".5",
                "e": "1_000",
                "f": "hello world",
                "g": "-x",
                "h": "http://x:80/p",
            },
        )

    def test_crlf_line_endings(self) -> None:
        parsed = parse_config("a:\r\n  b: 1\r\nc: two\r\n")
        self.assertEqual(parsed.data, {"a": {"b": 1}, "c": "two"})
        self.assertEqual([e.line for e in parsed.entries], [2, 3])

    def test_tab_after_colon_is_allowed(self) -> None:
        self.assertEqual(parse_config("a:\t5").data, {"a": 5})


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_config(""), ParsedConfig({}, ()))

    def test_only_comments_and_whitespace(self) -> None:
        self.assertEqual(parse_config("# c\n\n   \n\t\n"), ParsedConfig({}, ()))

    def test_integer_boundaries(self) -> None:
        big = 2**64
        data = parse_config(f"zero: 0\nneg: -0\nplus: +7\nbig: {big}\nsmall: -{big}").data
        self.assertEqual(data, {"zero": 0, "neg": 0, "plus": 7, "big": big, "small": -big})

    def test_key_characters(self) -> None:
        data = parse_config("_a-b_9: 1\nA: 2").data
        self.assertEqual(data, {"_a-b_9": 1, "A": 2})

    def test_same_key_in_different_mappings(self) -> None:
        data = parse_config("a:\n  x: 1\nb:\n  x: 2\n").data
        self.assertEqual(data, {"a": {"x": 1}, "b": {"x": 2}})

    def test_ordering_follows_source(self) -> None:
        parsed = parse_config("z: 1\na: 2\nm:\n  y: 3\n  b: 4\n")
        self.assertEqual(list(parsed.data), ["z", "a", "m"])
        self.assertEqual(list(parsed.data["m"]), ["y", "b"])  # type: ignore[arg-type]

    def test_deterministic_results(self) -> None:
        text = "b: 1\na:\n  c: 'x'\n  d: 2.5\n"
        self.assertEqual(parse_config(text), parse_config(text))

    def test_results_are_frozen(self) -> None:
        parsed = parse_config("a: 1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parsed.entries = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parsed.entries[0].value = 2  # type: ignore[misc]


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, reason: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.reason, reason)
        self.assertEqual(str(ctx.exception), f"line {line}: {reason}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, b"a: 1", 1, ["a: 1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_config(bad)  # type: ignore[arg-type]

    def test_duplicate_key(self) -> None:
        self.assert_error("a: 1\nb: 2\na: 3", 3, "duplicate key 'a' (first defined on line 1)")

    def test_duplicate_nested_key(self) -> None:
        self.assert_error("s:\n  x: 1\n  x: 2", 3, "duplicate key 'x' (first defined on line 2)")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("  a: 1", 1, "unexpected indentation")
        self.assert_error("a: 1\n  b: 2", 2, "unexpected indentation")

    def test_inconsistent_dedent(self) -> None:
        self.assert_error("a:\n    b: 1\n  c: 2", 3, "unindent does not match any outer level")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1", 2, "tabs are not allowed for indentation")

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text", 2, "expected 'key: value'")

    def test_invalid_key(self) -> None:
        for text in ("9a: 1", "a.b: 1", '"a": 1', ": 1", "a b: 1"):
            with self.subTest(text=text):
                self.assert_error(text, 1, "expected 'key: value'")

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1", 1, "expected a space after ':'")

    def test_sequences_unsupported(self) -> None:
        self.assert_error("a:\n  - 1", 2, "sequences are not supported")
        self.assert_error("-", 1, "sequences are not supported")

    def test_document_markers_unsupported(self) -> None:
        self.assert_error("---\na: 1", 1, "document markers are not supported")

    def test_unsupported_value_syntax(self) -> None:
        for value in ("[1, 2]", "{a: 1}", "&anchor x", "*ref", "!tag x", "|", ">", "- x"):
            with self.subTest(value=value):
                self.assert_error(f"a: {value}", 1, f"unsupported syntax starting with {value[0]!r}")

    def test_unterminated_quotes(self) -> None:
        self.assert_error('a: "open', 1, "unterminated quoted string")
        self.assert_error("a: 'open", 1, "unterminated quoted string")
        self.assert_error('a: "ends with backslash\\"', 1, "unterminated quoted string")

    def test_unknown_escape(self) -> None:
        self.assert_error('a: "\\x41"', 1, "unknown escape sequence '\\x'")

    def test_text_after_quoted_string(self) -> None:
        self.assert_error('a: "x" y', 1, "unexpected text after quoted string")

    def test_error_reports_first_problem_line(self) -> None:
        self.assert_error("a: 1\n\n# c\nb: 'x\nc: [", 4, "unterminated quoted string")


if __name__ == "__main__":
    unittest.main()

import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_046 import (
    ConfigDocument,
    ConfigEntry,
    YamlSubsetError,
    loads,
    parse_config,
)


class TestHappyPath(unittest.TestCase):
    def test_flat_typed_scalars(self) -> None:
        text = (
            "name: demo\n"
            "port: 8080\n"
            "ratio: 0.25\n"
            "debug: true\n"
            "verbose: False\n"
            "owner: null\n"
            "tilde: ~\n"
        )
        self.assertEqual(
            loads(text),
            {
                "name": "demo",
                "port": 8080,
                "ratio": 0.25,
                "debug": True,
                "verbose": False,
                "owner": None,
                "tilde": None,
            },
        )

    def test_nested_mappings_and_entries(self) -> None:
        text = "server:\n  host: localhost\n  tls:\n    enabled: yes\ntimeout: 30\n"
        doc = parse_config(text)
        self.assertEqual(
            doc.data,
            {"server": {"host": "localhost", "tls": {"enabled": "yes"}}, "timeout": 30},
        )
        self.assertEqual(
            doc.entries,
            (
                ConfigEntry(("server", "host"), "localhost", 2),
                ConfigEntry(("server", "tls", "enabled"), "yes", 4),
                ConfigEntry(("timeout",), 30, 5),
            ),
        )

    def test_dedent_to_enclosing_level(self) -> None:
        text = "a:\n  b:\n      c: 1\n  d: 2\ne: 3\n"
        self.assertEqual(loads(text), {"a": {"b": {"c": 1}, "d": 2}, "e": 3})

    def test_key_without_block_is_null_entry(self) -> None:
        doc = parse_config("a:\nb: 1\nc:\n")
        self.assertEqual(doc.data, {"a": None, "b": 1, "c": None})
        self.assertEqual(
            doc.entries,
            (ConfigEntry(("a",), None, 1), ConfigEntry(("b",), 1, 2), ConfigEntry(("c",), None, 3)),
        )

    def test_comments_and_blank_lines(self) -> None:
        text = "# header\n\nkey: value # trailing\n   \n  # indented comment\nurl: http://x/#frag\nopen: # comment only\n"
        doc = parse_config(text)
        self.assertEqual(doc.data, {"key": "value", "url": "http://x/#frag", "open": None})
        self.assertEqual([e.line for e in doc.entries], [3, 6, 7])

    def test_quoted_strings(self) -> None:
        text = (
            'a: "line\\none \\"q\\" \\\\ \\t"\n'
            "b: 'it''s # not a comment'\n"
            'c: "123"  # stays a string\n'
            "d: ''\n"
            'e: "true"\n'
        )
        self.assertEqual(
            loads(text),
            {"a": 'line\none "q" \\ \t', "b": "it's # not a comment", "c": "123", "d": "", "e": "true"},
        )

    def test_plain_strings_keep_inner_colons(self) -> None:
        self.assertEqual(loads("when: 12:30\nmsg: a: b\n"), {"when": "12:30", "msg": "a: b"})

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(loads("a:\r\n  b: 1\r\nc: x\r\n"), {"a": {"b": 1}, "c": "x"})

    def test_key_characters(self) -> None:
        self.assertEqual(loads("a.b-c_d: 1\n9lives: 2\n"), {"a.b-c_d": 1, "9lives": 2})

    def test_space_before_colon(self) -> None:
        self.assertEqual(loads("key : v\n"), {"key": "v"})


class TestScalars(unittest.TestCase):
    def value(self, token: str) -> object:
        return loads(f"v: {token}\n")["v"]

    def test_integers(self) -> None:
        big = "123456789012345678901234567890"
        for token, expected in (("0", 0), ("-0", 0), ("-7", -7), ("+42", 42), (big, int(big))):
            with self.subTest(token=token):
                result = self.value(token)
                self.assertIs(type(result), int)
                self.assertEqual(result, expected)

    def test_floats(self) -> None:
        for token, expected in (("1.5", 1.5), ("-0.5", -0.5), (".5", 0.5), ("2.", 2.0), ("1e3", 1000.0), ("+1.5E-2", 0.015)):
            with self.subTest(token=token):
                result = self.value(token)
                self.assertIsInstance(result, float)
                self.assertEqual(result, expected)

    def test_numeric_lookalikes_are_strings(self) -> None:
        for token in ("007", "1_000", "0x1F", "1.2.3", "inf", "nan", "-", "e5", "1e"):
            with self.subTest(token=token):
                self.assertEqual(self.value(token), token)

    def test_booleans_and_nulls(self) -> None:
        for token, expected in (("TRUE", True), ("True", True), ("FALSE", False), ("NULL", None), ("Null", None)):
            with self.subTest(token=token):
                self.assertIs(self.value(token), expected)
        self.assertEqual(self.value("yes"), "yes")
        self.assertEqual(self.value("tRuE"), "tRuE")


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "   \n\n", "# only a comment\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_config(text), ConfigDocument({}, ()))

    def test_no_trailing_newline(self) -> None:
        self.assertEqual(parse_config("a: 1").entries, (ConfigEntry(("a",), 1, 1),))

    def test_source_order_preserved(self) -> None:
        doc = parse_config("z: 1\na: 2\nm:\n  y: 3\n  b: 4\n")
        self.assertEqual(list(doc.data), ["z", "a", "m"])
        self.assertEqual(list(doc.data["m"]), ["y", "b"])  # type: ignore[arg-type]
        self.assertEqual([e.path for e in doc.entries], [("z",), ("a",), ("m", "y"), ("m", "b")])

    def test_deterministic_results(self) -> None:
        text = "b: 1\na:\n  c: 'x'\n"
        self.assertEqual(parse_config(text), parse_config(text))

    def test_same_key_in_different_mappings(self) -> None:
        self.assertEqual(loads("a:\n  k: 1\nb:\n  k: 2\n"), {"a": {"k": 1}, "b": {"k": 2}})

    def test_results_are_frozen(self) -> None:
        doc = parse_config("a: 1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries[0].value = 2  # type: ignore[misc]


class TestErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, message: str) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertEqual(ctx.exception.message, message)
        self.assertEqual(str(ctx.exception), f"line {line}: {message}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"a: 1", 3, ["a: 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_config(bad)  # type: ignore[arg-type]

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\njust text\n", 2, "expected 'key: value'")

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1\n", 1, "expected a space after ':'")

    def test_empty_and_invalid_keys(self) -> None:
        self.assert_error(": v\n", 1, "empty key")
        self.assert_error("bad key: v\n", 1, "invalid key 'bad key'")
        self.assert_error('"q": v\n', 1, "invalid key '\"q\"'")
        self.assert_error("-x: v\n", 1, "invalid key '-x'")

    def test_duplicate_keys(self) -> None:
        self.assert_error("a: 1\nb: 2\na: 3\n", 3, "duplicate key 'a'")
        self.assert_error("a:\n  b: 1\n  b: 2\n", 3, "duplicate key 'b'")

    def test_unexpected_indentation(self) -> None:
        self.assert_error("  a: 1\n", 1, "unexpected indentation")
        self.assert_error("a: 1\n  b: 2\n", 2, "unexpected indentation")
        self.assert_error("a:\n  b: 1\n    c: 2\n", 3, "unexpected indentation")

    def test_inconsistent_dedent(self) -> None:
        self.assert_error("a:\n    b: 1\n  c: 2\n", 3, "dedent does not match any enclosing block")

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1\n", 2, "indentation must use spaces only")
        self.assert_error("a:\n  \tb: 1\n", 2, "indentation must use spaces only")

    def test_sequences_rejected(self) -> None:
        self.assert_error("items:\n  - a\n", 2, "sequences are not supported")
        self.assert_error("-\n", 1, "sequences are not supported")

    def test_unsupported_value_syntax(self) -> None:
        for token in ("[1, 2]", "{a: 1}", "&anchor", "*alias", "!tag x", "|", ">"):
            with self.subTest(token=token):
                self.assert_error(f"v: {token}\n", 1, f"unsupported value syntax {token[0]!r}")

    def test_unterminated_strings(self) -> None:
        self.assert_error('a: 1\nb: "open\n', 2, "unterminated double-quoted string")
        self.assert_error("b: 'open\n", 1, "unterminated single-quoted string")
        self.assert_error('b: "ends with \\"\n', 1, "unterminated double-quoted string")

    def test_bad_escape(self) -> None:
        self.assert_error('a: "\\x41"\n', 1, "unsupported escape '\\x'")
        self.assert_error('a: "trailing\\', 1, "unsupported escape '\\'")

    def test_text_after_closing_quote(self) -> None:
        self.assert_error('a: "x" y\n', 1, "unexpected text after closing quote")
        self.assert_error("a: 'x'#c\n", 1, "unexpected text after closing quote")

    def test_error_does_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(f"password: {secret}\n  extra: 1\n")
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

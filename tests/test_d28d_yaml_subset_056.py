import unittest

from repo_ready.d28d_yaml_subset_056 import (
    YamlEntry,
    YamlMapping,
    YamlSubsetError,
    flatten_yaml_subset,
    parse_yaml_subset,
)


class TestParseHappyPaths(unittest.TestCase):
    def test_flat_typed_scalars(self) -> None:
        text = "name: repo\ncount: 42\nratio: 1.5\nenabled: true\noff: false\nnothing: null\ntilde: ~\n"
        mapping = parse_yaml_subset(text)
        values = {e.key: e.value for e in mapping.entries}
        self.assertEqual(
            values,
            {
                "name": "repo",
                "count": 42,
                "ratio": 1.5,
                "enabled": True,
                "off": False,
                "nothing": None,
                "tilde": None,
            },
        )
        self.assertIsInstance(values["count"], int)
        self.assertIsInstance(values["ratio"], float)

    def test_negative_and_exponent_numbers(self) -> None:
        mapping = parse_yaml_subset("a: -7\nb: +3\nc: 2.5e3\nd: 0\n")
        self.assertEqual([e.value for e in mapping.entries], [-7, 3, 2500.0, 0])

    def test_leading_zero_is_string(self) -> None:
        mapping = parse_yaml_subset("code: 007\n")
        self.assertEqual(mapping.entries[0].value, "007")

    def test_nested_mapping(self) -> None:
        text = "server:\n  host: localhost\n  port: 8080\n  tls:\n    enabled: true\nname: app\n"
        mapping = parse_yaml_subset(text)
        self.assertEqual([e.key for e in mapping.entries], ["server", "name"])
        server = mapping.entries[0].value
        self.assertIsInstance(server, YamlMapping)
        self.assertEqual(server.get("port").value, 8080)
        tls = server.get("tls").value
        self.assertEqual(tls.get("enabled").value, True)
        self.assertEqual(mapping.get("name").value, "app")

    def test_line_numbers(self) -> None:
        text = "# header\n\nserver:\n  port: 1\nname: x\n"
        mapping = parse_yaml_subset(text)
        self.assertEqual(mapping.get("server").line, 3)
        self.assertEqual(mapping.get("name").line, 5)
        self.assertEqual(mapping.get("server").value.get("port").line, 4)

    def test_comments_and_blank_lines(self) -> None:
        text = "# top\n\na: 1  # trailing\n   # indented comment\nb: 'x # not comment'\n"
        mapping = parse_yaml_subset(text)
        self.assertEqual(mapping.get("a").value, 1)
        self.assertEqual(mapping.get("b").value, "x # not comment")

    def test_quoted_strings_and_escapes(self) -> None:
        text = 'a: "tab\\there"\nb: "say \\"hi\\""\nc: \'it\'\'s\'\nd: "back\\\\slash"\n'
        mapping = parse_yaml_subset(text)
        self.assertEqual(mapping.get("a").value, "tab\there")
        self.assertEqual(mapping.get("b").value, 'say "hi"')
        self.assertEqual(mapping.get("c").value, "it's")
        self.assertEqual(mapping.get("d").value, "back\\slash")

    def test_quoted_values_stay_strings(self) -> None:
        mapping = parse_yaml_subset("a: '42'\nb: \"true\"\n")
        self.assertEqual(mapping.get("a").value, "42")
        self.assertEqual(mapping.get("b").value, "true")

    def test_crlf_line_endings(self) -> None:
        mapping = parse_yaml_subset("a: 1\r\nb:\r\n  c: 2\r\n")
        self.assertEqual(mapping.get("a").value, 1)
        self.assertEqual(mapping.get("b").value.get("c").value, 2)

    def test_empty_value_is_null(self) -> None:
        mapping = parse_yaml_subset("a:\nb: 1\n")
        self.assertIsNone(mapping.get("a").value)

    def test_empty_and_comment_only_input(self) -> None:
        self.assertEqual(parse_yaml_subset(""), YamlMapping(()))
        self.assertEqual(parse_yaml_subset("\n\n# only\n"), YamlMapping(()))

    def test_get_missing_key(self) -> None:
        self.assertIsNone(parse_yaml_subset("a: 1\n").get("zzz"))

    def test_entries_are_typed(self) -> None:
        mapping = parse_yaml_subset("a: 1\n")
        self.assertIsInstance(mapping.entries[0], YamlEntry)
        self.assertEqual(mapping.entries[0], YamlEntry("a", 1, 1))

    def test_key_preserves_dots_and_dashes(self) -> None:
        mapping = parse_yaml_subset("my-key.sub_1: v\n")
        self.assertEqual(mapping.get("my-key.sub_1").value, "v")


class TestBoundaryCases(unittest.TestCase):
    def test_dedent_returns_to_parent_level(self) -> None:
        text = "a:\n  b:\n    c: 1\n  d: 2\ne: 3\n"
        mapping = parse_yaml_subset(text)
        a = mapping.get("a").value
        self.assertEqual(a.get("b").value.get("c").value, 1)
        self.assertEqual(a.get("d").value, 2)
        self.assertEqual(a.get("d").line, 4)
        self.assertEqual(mapping.get("e").value, 3)

    def test_last_item_without_trailing_newline(self) -> None:
        mapping = parse_yaml_subset("a: 1\nlast: end")
        self.assertEqual(mapping.get("last").value, "end")
        self.assertEqual(mapping.get("last").line, 2)

    def test_non_numeric_word_among_numbers_stays_string(self) -> None:
        mapping = parse_yaml_subset("a: 1\nb: 2x\nc: 3\n")
        self.assertEqual([e.value for e in mapping.entries], [1, "2x", 3])

    def test_empty_nested_key_is_null_then_sibling(self) -> None:
        mapping = parse_yaml_subset("a:\n  b:\nc: 1\n")
        a = mapping.get("a").value
        self.assertIsNone(a.get("b").value)
        self.assertEqual(mapping.get("c").value, 1)

    def test_nested_mapping_is_not_scalar(self) -> None:
        mapping = parse_yaml_subset("a:\n  b: 1\n")
        self.assertIsInstance(mapping.get("a").value, YamlMapping)

    def test_error_after_valid_nested_block_reports_its_line(self) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_yaml_subset("a:\n  b: 1\n  c\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_value_with_colon_is_kept(self) -> None:
        mapping = parse_yaml_subset("url: http://x.y:8080/path\n")
        self.assertEqual(mapping.get("url").value, "http://x.y:8080/path")

    def test_flatten_preserves_document_order(self) -> None:
        text = "z: 1\na:\n  y: 2\n  b: 3\n"
        rows = flatten_yaml_subset(parse_yaml_subset(text))
        self.assertEqual([r[0] for r in rows], ["z", "a.y", "a.b"])
        self.assertEqual([r[2] for r in rows], [1, 3, 4])


class TestFlatten(unittest.TestCase):
    def test_flatten_nested(self) -> None:
        text = "server:\n  host: h\n  tls:\n    on: true\nname: app\n"
        rows = flatten_yaml_subset(parse_yaml_subset(text))
        self.assertEqual(
            rows,
            [("server.host", "h", 2), ("server.tls.on", True, 4), ("name", "app", 5)],
        )

    def test_flatten_empty_mapping(self) -> None:
        self.assertEqual(flatten_yaml_subset(YamlMapping(())), [])

    def test_flatten_with_prefix_and_null(self) -> None:
        rows = flatten_yaml_subset(parse_yaml_subset("a:\n"), prefix="root")
        self.assertEqual(rows, [("root.a", None, 1)])

    def test_flatten_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            flatten_yaml_subset({"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            flatten_yaml_subset(YamlMapping(()), prefix=3)  # type: ignore[arg-type]


class TestSyntaxErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int | None) -> None:
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_yaml_subset(text)
        self.assertEqual(ctx.exception.line, line)
        if line is not None:
            self.assertIn(f"line {line}:", str(ctx.exception))

    def test_missing_colon(self) -> None:
        self.assert_error("a: 1\nbroken line\n", 2)

    def test_missing_space_after_colon(self) -> None:
        self.assert_error("a:1\n", 1)

    def test_invalid_key(self) -> None:
        self.assert_error("bad key: 1\n", 1)
        self.assert_error(": 1\n", 1)

    def test_duplicate_key(self) -> None:
        self.assert_error("a: 1\nb: 2\na: 3\n", 3)

    def test_duplicate_key_in_nested_block(self) -> None:
        self.assert_error("s:\n  x: 1\n  x: 2\n", 3)

    def test_top_level_indent(self) -> None:
        self.assert_error("  a: 1\n", 1)

    def test_unexpected_indent(self) -> None:
        self.assert_error("a: 1\n    b: 2\n", 2)

    def test_tab_indentation(self) -> None:
        self.assert_error("a:\n\tb: 1\n", 2)

    def test_unterminated_quotes(self) -> None:
        self.assert_error('a: "open\n', 1)
        self.assert_error("a: 'open\n", 1)

    def test_text_after_closing_quote(self) -> None:
        self.assert_error('a: "x" y\n', 1)
        self.assert_error("a: 'x' y\n", 1)

    def test_invalid_escape(self) -> None:
        self.assert_error('a: "bad \\q"\n', 1)

    def test_flow_collections_rejected(self) -> None:
        self.assert_error("a: [1, 2]\n", 1)
        self.assert_error("a: {x: 1}\n", 1)

    def test_wrong_type_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_yaml_subset(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_yaml_subset(b"a: 1")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_yaml_subset("nope\n")

    def test_error_without_line(self) -> None:
        error = YamlSubsetError("plain")
        self.assertIsNone(error.line)
        self.assertEqual(str(error), "plain")


if __name__ == "__main__":
    unittest.main()

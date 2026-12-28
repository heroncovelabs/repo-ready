import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_yaml_subset_076 import (
    ConfigDocument,
    ConfigEntry,
    ConfigSyntaxError,
    parse_config,
)


class TestScalars(unittest.TestCase):
    def value_of(self, raw: str):
        return parse_config(f"k: {raw}\n").get("k")

    def test_null_forms(self) -> None:
        self.assertIsNone(self.value_of("null"))
        self.assertIsNone(self.value_of("~"))
        doc = parse_config("k:\n")
        self.assertIsNone(doc.get("k"))

    def test_booleans_are_lowercase_only(self) -> None:
        self.assertIs(self.value_of("true"), True)
        self.assertIs(self.value_of("false"), False)
        self.assertEqual(self.value_of("True"), "True")
        self.assertEqual(self.value_of("FALSE"), "FALSE")

    def test_integers(self) -> None:
        self.assertEqual(self.value_of("0"), 0)
        self.assertEqual(self.value_of("42"), 42)
        self.assertEqual(self.value_of("-7"), -7)
        self.assertEqual(self.value_of("+3"), 3)
        self.assertIsInstance(self.value_of("42"), int)

    def test_floats(self) -> None:
        self.assertEqual(self.value_of("1.5"), 1.5)
        self.assertEqual(self.value_of("-0.25"), -0.25)
        self.assertIsInstance(self.value_of("1.5"), float)

    def test_numeric_lookalikes_stay_strings(self) -> None:
        self.assertEqual(self.value_of("1e3"), "1e3")
        self.assertEqual(self.value_of("1."), "1.")
        self.assertEqual(self.value_of("0x1F"), "0x1F")
        self.assertEqual(self.value_of("1_000"), "1_000")

    def test_quoted_strings_are_unquoted(self) -> None:
        self.assertEqual(self.value_of('"42"'), "42")
        self.assertEqual(self.value_of("'true'"), "true")
        self.assertEqual(self.value_of("\"it's\""), "it's")
        self.assertEqual(self.value_of('""'), "")

    def test_plain_strings(self) -> None:
        self.assertEqual(self.value_of("hello world"), "hello world")
        self.assertEqual(self.value_of("/var/log/app"), "/var/log/app")

    def test_inline_comments_are_removed(self) -> None:
        self.assertEqual(parse_config("k: 8080  # port\n").get("k"), 8080)
        self.assertEqual(parse_config("k: 'a # b'  # c\n").get("k"), "a # b")
        self.assertEqual(parse_config("k: a#b\n").get("k"), "a#b")


class TestStructure(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_config(""), ConfigDocument(entries=()))

    def test_only_blanks_and_comments(self) -> None:
        self.assertEqual(parse_config("\n  \n# note\n   # indented note\n"), ConfigDocument(entries=()))

    def test_flat_entries_keep_line_numbers_and_order(self) -> None:
        doc = parse_config("# header\nzeta: 1\n\nalpha: two\n")
        self.assertEqual(
            doc.entries,
            (
                ConfigEntry("zeta", 2, 0, value=1),
                ConfigEntry("alpha", 4, 0, value="two"),
            ),
        )

    def test_nested_mapping(self) -> None:
        doc = parse_config("db:\n  host: localhost\n  port: 5432\n  opts:\n    ssl: true\nname: app\n")
        db = doc.entries[0]
        self.assertEqual(db.key, "db")
        self.assertTrue(db.is_mapping)
        self.assertIsNone(db.value)
        self.assertEqual(db.line, 1)
        self.assertEqual(
            db.children,
            (
                ConfigEntry("host", 2, 1, value="localhost"),
                ConfigEntry("port", 3, 1, value=5432),
                ConfigEntry(
                    "opts",
                    4,
                    1,
                    is_mapping=True,
                    children=(ConfigEntry("ssl", 5, 2, value=True),),
                ),
            ),
        )
        self.assertEqual(doc.entries[1], ConfigEntry("name", 6, 0, value="app"))

    def test_get_dotted_paths(self) -> None:
        doc = parse_config("db:\n  port: 5432\n  opts:\n    ssl: false\n")
        self.assertEqual(doc.get("db.port"), 5432)
        self.assertIs(doc.get("db.opts.ssl"), False)

    def test_get_missing_or_mapping_raises_key_error(self) -> None:
        doc = parse_config("db:\n  port: 1\n")
        for path in ("", "nope", "db.nope", "db", "db.port.x"):
            with self.subTest(path=path), self.assertRaises(KeyError):
                doc.get(path)

    def test_get_rejects_non_string_path(self) -> None:
        with self.assertRaises(KeyError):
            parse_config("a: 1\n").get(None)  # type: ignore[arg-type]

    def test_empty_nested_key_is_a_null_leaf(self) -> None:
        doc = parse_config("a:\nb: 2\n")
        self.assertEqual(doc.entries[0], ConfigEntry("a", 1, 0, value=None))

    def test_document_and_entries_are_frozen(self) -> None:
        doc = parse_config("a: 1\n")
        with self.assertRaises(FrozenInstanceError):
            doc.entries = ()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            doc.entries[0].value = 2  # type: ignore[misc]

    def test_key_characters(self) -> None:
        doc = parse_config("my-key.sub_1: x\n")
        self.assertEqual(doc.entries, (ConfigEntry("my-key.sub_1", 1, 0, value="x"),))
        self.assertEqual(parse_config("my-key_1: x\n").get("my-key_1"), "x")


class TestErrors(unittest.TestCase):
    def assertSyntax(self, text: str, line: int) -> None:
        with self.assertRaises(ConfigSyntaxError) as ctx:
            parse_config(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, 3, b"a: 1", ["a: 1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_config(bad)  # type: ignore[arg-type]

    def test_line_without_colon(self) -> None:
        self.assertSyntax("a: 1\njust text\n", 2)

    def test_missing_space_after_colon(self) -> None:
        self.assertSyntax("a:1\n", 1)

    def test_empty_and_invalid_keys(self) -> None:
        self.assertSyntax(": value\n", 1)
        self.assertSyntax("bad key: 1\n", 1)
        self.assertSyntax("a/b: 1\n", 1)

    def test_odd_indentation(self) -> None:
        self.assertSyntax("a:\n   b: 1\n", 2)

    def test_tabs_rejected(self) -> None:
        self.assertSyntax("a:\n\tb: 1\n", 2)

    def test_jump_of_two_levels_rejected(self) -> None:
        self.assertSyntax("a:\n    b: 1\n", 2)

    def test_first_line_indented_rejected(self) -> None:
        self.assertSyntax("  a: 1\n", 1)

    def test_indent_after_scalar_rejected(self) -> None:
        self.assertSyntax("a: 1\n  b: 2\n", 2)

    def test_duplicate_key_in_same_mapping(self) -> None:
        self.assertSyntax("a: 1\nb: 2\na: 3\n", 3)

    def test_same_key_in_different_mappings_is_fine(self) -> None:
        doc = parse_config("x:\n  a: 1\ny:\n  a: 2\n")
        self.assertEqual(doc.get("x.a"), 1)
        self.assertEqual(doc.get("y.a"), 2)

    def test_sequences_rejected(self) -> None:
        self.assertSyntax("a:\n  - one\n", 2)

    def test_flow_collections_rejected(self) -> None:
        self.assertSyntax("a: [1, 2]\n", 1)
        self.assertSyntax("a: {b: 1}\n", 1)

    def test_error_message_names_line(self) -> None:
        with self.assertRaises(ConfigSyntaxError) as ctx:
            parse_config("ok: 1\nnope\n")
        self.assertEqual(str(ctx.exception), "line 2: expected 'key: value' or 'key:'")


class TestAwkwardInputs(unittest.TestCase):
    def test_value_containing_colons_keeps_full_text(self) -> None:
        doc = parse_config("url: http://db:5432/app\n")
        self.assertEqual(doc.get("url"), "http://db:5432/app")

    def test_comment_after_mapping_header(self) -> None:
        doc = parse_config("db:  # main database\n  port: 5432\n")
        self.assertTrue(doc.entries[0].is_mapping)
        self.assertEqual(doc.get("db.port"), 5432)
        self.assertEqual(doc.entries[0].line, 1)

    def test_comment_only_value_is_null(self) -> None:
        self.assertIsNone(parse_config("k: # nothing here\n").get("k"))

    def test_trailing_whitespace_after_typed_value(self) -> None:
        self.assertEqual(parse_config("k: 1   \n").get("k"), 1)
        self.assertEqual(parse_config("k: true\t\n").get("k"), True)

    def test_partly_numeric_value_stays_string(self) -> None:
        self.assertEqual(parse_config("port: 80a\n").get("port"), "80a")
        self.assertEqual(parse_config("version: 1.2.3\n").get("version"), "1.2.3")

    def test_lone_quote_character_stays_string(self) -> None:
        self.assertEqual(parse_config("k: '\n").get("k"), "'")
        self.assertEqual(parse_config('k: "\n').get("k"), '"')

    def test_tab_inside_value_is_kept(self) -> None:
        self.assertEqual(parse_config("k: a\tb\n").get("k"), "a\tb")

    def test_dedent_to_middle_level_returns_to_parent(self) -> None:
        doc = parse_config("a:\n  b:\n    c: 1\n  d: 2\ne: 3\n")
        self.assertEqual(doc.get("a.b.c"), 1)
        self.assertEqual(doc.get("a.d"), 2)
        self.assertEqual(doc.get("e"), 3)
        self.assertEqual(doc.entries[0].children[1], ConfigEntry("d", 4, 1, value=2))
        self.assertEqual(doc.entries[1], ConfigEntry("e", 5, 0, value=3))

    def test_line_numbers_across_blank_and_comment_lines(self) -> None:
        text = "# top\n\nhost: a\n\n# gap\nsvc:\n\n  port: 1\n  # inner\n  tls: on\n"
        doc = parse_config(text)
        self.assertEqual(
            doc.entries,
            (
                ConfigEntry("host", 3, 0, value="a"),
                ConfigEntry(
                    "svc",
                    6,
                    0,
                    is_mapping=True,
                    children=(
                        ConfigEntry("port", 8, 1, value=1),
                        ConfigEntry("tls", 10, 1, value="on"),
                    ),
                ),
            ),
        )

    def test_every_entry_in_a_deep_tree_has_its_own_line_and_depth(self) -> None:
        doc = parse_config("a:\n  b:\n    c: 1\n    d: x\n")
        a = doc.entries[0]
        b = a.children[0]
        self.assertEqual((a.line, a.depth), (1, 0))
        self.assertEqual((b.line, b.depth), (2, 1))
        self.assertEqual((b.children[0].line, b.children[0].depth), (3, 2))
        self.assertEqual((b.children[1].line, b.children[1].depth), (4, 2))

    def test_duplicate_key_after_nested_mapping(self) -> None:
        with self.assertRaises(ConfigSyntaxError) as ctx:
            parse_config("a:\n  b: 1\na:\n  c: 2\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_parse_after_failed_parse_is_unaffected(self) -> None:
        with self.assertRaises(ConfigSyntaxError):
            parse_config("a: [\n")
        doc = parse_config("a: 1\n")
        self.assertEqual(doc.entries, (ConfigEntry("a", 1, 0, value=1),))

    def test_empty_key_under_mapping_is_error(self) -> None:
        with self.assertRaises(ConfigSyntaxError) as ctx:
            parse_config("a:\n  : 1\n")
        self.assertEqual(ctx.exception.line, 2)

    def test_last_line_without_trailing_newline(self) -> None:
        doc = parse_config("a:\n  b: 2")
        self.assertEqual(doc.get("a.b"), 2)


if __name__ == "__main__":
    unittest.main()

import dataclasses
import unittest

from repo_ready.d28d_yaml_subset_166 import (
    MAX_DEPTH,
    MAX_INTEGER_DIGITS,
    ConfigDocument,
    ConfigNode,
    FlatEntry,
    YamlSubsetError,
    parse_config,
    parse_scalar,
)


def flat(text):
    return [(e.path, e.value, e.line) for e in parse_config(text).flatten()]


class TestEmptyInput(unittest.TestCase):
    def test_empty_string_gives_empty_document(self):
        self.assertEqual(parse_config(""), ConfigDocument(entries=()))

    def test_only_blank_lines_and_comments(self):
        self.assertEqual(parse_config("\n  \n# note\n   # indented note\n").entries, ())

    def test_empty_document_flatten_is_empty(self):
        self.assertEqual(parse_config("").flatten(), ())

    def test_default_document_is_empty(self):
        self.assertEqual(ConfigDocument().entries, ())


class TestScalarTypes(unittest.TestCase):
    def test_booleans(self):
        self.assertIs(parse_scalar("true"), True)
        self.assertIs(parse_scalar("false"), False)

    def test_nulls(self):
        self.assertIsNone(parse_scalar("null"))
        self.assertIsNone(parse_scalar("~"))

    def test_integers(self):
        self.assertEqual(parse_scalar("0"), 0)
        self.assertEqual(parse_scalar("-17"), -17)
        self.assertEqual(parse_scalar("+5"), 5)
        self.assertIsInstance(parse_scalar("42"), int)

    def test_integer_boundary_digits(self):
        big = "9" * MAX_INTEGER_DIGITS
        self.assertEqual(parse_scalar(big), int(big))

    def test_integer_too_many_digits(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar("9" * (MAX_INTEGER_DIGITS + 1))

    def test_leading_zero_is_string_not_int(self):
        self.assertEqual(parse_scalar("007"), "007")

    def test_floats(self):
        self.assertEqual(parse_scalar("1.5"), 1.5)
        self.assertIsInstance(parse_scalar("1.5"), float)
        self.assertEqual(parse_scalar("-0.25"), -0.25)
        self.assertEqual(parse_scalar("2e3"), 2000.0)
        self.assertEqual(parse_scalar("1.5E-2"), 0.015)

    def test_float_out_of_range_is_error(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar("1" + "0" * 400 + ".0")

    def test_bare_string(self):
        self.assertEqual(parse_scalar("hello world"), "hello world")

    def test_bare_string_that_looks_numeric_but_is_not(self):
        self.assertEqual(parse_scalar("1.2.3"), "1.2.3")
        self.assertEqual(parse_scalar("-"), "-")

    def test_double_quoted_keeps_type_as_string(self):
        self.assertEqual(parse_scalar('"42"'), "42")
        self.assertEqual(parse_scalar('"true"'), "true")

    def test_single_quoted_string(self):
        self.assertEqual(parse_scalar("'it''s'"), "it's")

    def test_double_quoted_escapes(self):
        self.assertEqual(parse_scalar(r'"a\"b\\c\nd\te"'), 'a"b\\c\nd\te')

    def test_quoted_empty_string(self):
        self.assertEqual(parse_scalar('""'), "")
        self.assertEqual(parse_scalar("''"), "")

    def test_scalar_strips_surrounding_spaces(self):
        self.assertEqual(parse_scalar("  true  "), True)

    def test_scalar_rejects_empty(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar("")
        with self.assertRaises(YamlSubsetError):
            parse_scalar("   ")

    def test_scalar_rejects_text_after_quote(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar('"a" b')

    def test_scalar_rejects_unterminated_quote(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar('"abc')

    def test_scalar_rejects_flow_syntax(self):
        for token in ("[1, 2]", "{a: 1}", "|", "&anchor", "*alias", "!tag", "%x", "@x"):
            with self.subTest(token=token):
                with self.assertRaises(YamlSubsetError):
                    parse_scalar(token)

    def test_scalar_rejects_colon_in_bare_value(self):
        with self.assertRaises(YamlSubsetError):
            parse_scalar("a: b")
        with self.assertRaises(YamlSubsetError):
            parse_scalar("a:")

    def test_scalar_type_errors(self):
        for bad in (None, 1, 1.0, True, b"x", ["x"], {"x": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_scalar(bad)


class TestFlatPairs(unittest.TestCase):
    def test_simple_pairs_in_order(self):
        text = "name: repo\nport: 8080\ndebug: false\nratio: 0.5\nowner: ~\n"
        self.assertEqual(
            flat(text),
            [
                ("name", "repo", 1),
                ("port", 8080, 2),
                ("debug", False, 3),
                ("ratio", 0.5, 4),
                ("owner", None, 5),
            ],
        )

    def test_order_is_source_order_not_sorted(self):
        self.assertEqual([e.path for e in parse_config("z: 1\na: 2\nm: 3\n").flatten()], ["z", "a", "m"])

    def test_comments_and_blank_lines_keep_line_numbers(self):
        text = "# header\n\na: 1  # trailing\n   # indented\nb: 2\n"
        self.assertEqual(flat(text), [("a", 1, 3), ("b", 2, 5)])

    def test_hash_inside_quotes_is_not_comment(self):
        self.assertEqual(flat('a: "x # y"\n'), [("a", "x # y", 1)])
        self.assertEqual(flat("a: 'x #y'\n"), [("a", "x #y", 1)])

    def test_bare_hash_without_space_is_part_of_value(self):
        self.assertEqual(flat("a: x#y\n"), [("a", "x#y", 1)])

    def test_trailing_spaces_ignored(self):
        self.assertEqual(flat("a: 1   \n"), [("a", 1, 1)])

    def test_empty_value_without_children_is_null(self):
        self.assertEqual(flat("a:\nb: 1\n"), [("a", None, 1), ("b", 1, 2)])

    def test_value_with_trailing_comment_after_quote(self):
        self.assertEqual(flat('a: "v"  # note\n'), [("a", "v", 1)])

    def test_key_charset(self):
        self.assertEqual(flat("_a.b-c_9: 1\n"), [("_a.b-c_9", 1, 1)])

    def test_no_trailing_newline(self):
        self.assertEqual(flat("a: 1"), [("a", 1, 1)])

    def test_flat_entries_are_frozen_dataclasses(self):
        entry = parse_config("a: 1\n").flatten()[0]
        self.assertIsInstance(entry, FlatEntry)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = 2


class TestNesting(unittest.TestCase):
    def test_nested_mapping_paths(self):
        text = "server:\n  host: localhost\n  port: 80\ndb:\n  name: main\n"
        self.assertEqual(
            flat(text),
            [
                ("server.host", "localhost", 2),
                ("server.port", 80, 3),
                ("db.name", "main", 5),
            ],
        )

    def test_deep_nesting(self):
        text = "a:\n  b:\n    c:\n      d: 1\n"
        self.assertEqual(flat(text), [("a.b.c.d", 1, 4)])

    def test_nodes_structure(self):
        doc = parse_config("a:\n  b: 1\n")
        self.assertEqual(
            doc.entries,
            (
                ConfigNode(
                    "a",
                    1,
                    True,
                    None,
                    (ConfigNode("b", 2, False, 1),),
                ),
            ),
        )

    def test_mapping_followed_by_top_level_key(self):
        text = "a:\n  b: 1\nc: 2\n"
        self.assertEqual(flat(text), [("a.b", 1, 2), ("c", 2, 3)])

    def test_same_child_key_under_different_parents(self):
        text = "a:\n  name: x\nb:\n  name: y\n"
        self.assertEqual(flat(text), [("a.name", "x", 2), ("b.name", "y", 4)])

    def test_comment_between_parent_and_children(self):
        text = "a:\n# c\n  b: 1\n"
        self.assertEqual(flat(text), [("a.b", 1, 3)])

    def test_nested_empty_value_is_null(self):
        text = "a:\n  b:\n  c: 1\n"
        self.assertEqual(flat(text), [("a.b", None, 2), ("a.c", 1, 3)])

    def test_maximum_depth_accepted(self):
        lines = []
        for level in range(MAX_DEPTH):
            lines.append(" " * (2 * level) + f"k{level}:")
        lines.append(" " * (2 * MAX_DEPTH) + "leaf: 1")
        doc = parse_config("\n".join(lines) + "\n")
        self.assertEqual(len(doc.flatten()), 1)

    def test_depth_beyond_maximum_rejected(self):
        lines = []
        for level in range(MAX_DEPTH + 2):
            lines.append(" " * (2 * level) + f"k{level}:")
        lines.append(" " * (2 * (MAX_DEPTH + 2)) + "leaf: 1")
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config("\n".join(lines) + "\n")
        self.assertIn("too deep", str(ctx.exception))


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntax(self, text, line=None):
        with self.assertRaises(YamlSubsetError) as ctx:
            parse_config(text)
        self.assertIsInstance(ctx.exception, ValueError)
        if line is not None:
            self.assertEqual(ctx.exception.line, line)
        return ctx.exception

    def test_missing_colon(self):
        self.assertSyntax("just words\n", 1)

    def test_colon_without_space(self):
        self.assertSyntax("a:1\n", 1)

    def test_line_number_reported_after_good_lines(self):
        self.assertSyntax("a: 1\nb: 2\n bad\n", 3)

    def test_invalid_key_characters(self):
        self.assertSyntax("a b: 1\n", 1)
        self.assertSyntax("1a: 1\n", 1)
        self.assertSyntax(": 1\n", 1)

    def test_duplicate_key_same_level(self):
        err = self.assertSyntax("a: 1\nb: 2\na: 3\n", 3)
        self.assertIn("duplicate", str(err))

    def test_duplicate_key_in_nested_mapping(self):
        self.assertSyntax("a:\n  x: 1\n  x: 2\n", 3)

    def test_same_key_at_different_levels_is_not_duplicate(self):
        self.assertEqual(flat("a: 1\nb:\n  a: 2\n"), [("a", 1, 1), ("b.a", 2, 3)])

    def test_tab_indentation(self):
        self.assertSyntax("a:\n\tb: 1\n", 2)

    def test_tab_in_value_rejected(self):
        self.assertSyntax("a: x\ty\n", 1)

    def test_carriage_return_rejected(self):
        self.assertSyntax("a: 1\r\nb: 2\r\n", 1)

    def test_control_character_rejected(self):
        self.assertSyntax("a: \x07\n", 1)

    def test_odd_indentation(self):
        self.assertSyntax("a:\n   b: 1\n", 2)

    def test_unexpected_indent_at_top_level(self):
        self.assertSyntax("a: 1\n  b: 2\n", 2)

    def test_child_indent_must_be_exactly_two_more(self):
        self.assertSyntax("a:\n    b: 1\n", 2)

    def test_indented_child_after_value(self):
        self.assertSyntax("a: 1\n  b: 2\n", 2)

    def test_dedent_to_unknown_level(self):
        self.assertSyntax("a:\n  b:\n    c: 1\n   d: 2\n", 4)

    def test_unterminated_double_quote(self):
        self.assertSyntax('a: "abc\n', 1)

    def test_unterminated_single_quote(self):
        self.assertSyntax("a: 'abc\n", 1)

    def test_text_after_closing_quote(self):
        self.assertSyntax('a: "x" y\n', 1)

    def test_unsupported_escape(self):
        self.assertSyntax('a: "\\q"\n', 1)

    def test_trailing_backslash_in_quote(self):
        self.assertSyntax('a: "x\\"\n', 1)

    def test_flow_collection_rejected(self):
        self.assertSyntax("a: [1, 2]\n", 1)
        self.assertSyntax("a: {x: 1}\n", 1)

    def test_empty_bare_value_after_comment_not_error(self):
        self.assertEqual(flat("a: # only comment\n"), [("a", None, 1)])

    def test_bare_value_with_colon_space(self):
        self.assertSyntax("a: b: c\n", 1)

    def test_bad_value_with_mapping_child(self):
        self.assertSyntax("a: 1\n  b: 2\n", 2)

    def test_error_message_names_line(self):
        err = self.assertSyntax("ok: 1\n???\n", 2)
        self.assertIn("line 2", str(err))
        self.assertEqual(err.line, 2)

    def test_non_string_input_is_type_error(self):
        for bad in (None, 1, b"a: 1", ["a: 1"], {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_config(bad)


class TestDataModel(unittest.TestCase):
    def test_document_is_frozen(self):
        doc = parse_config("a: 1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            doc.entries = ()

    def test_same_text_gives_equal_documents(self):
        text = "a:\n  b: 1\nc: x\n"
        self.assertEqual(parse_config(text), parse_config(text))
        self.assertEqual(parse_config(text).flatten(), parse_config(text).flatten())

    def test_scalar_node_fields(self):
        node = parse_config("k: v\n").entries[0]
        self.assertEqual((node.key, node.line, node.is_mapping, node.value, node.children),
                         ("k", 1, False, "v", ()))

    def test_mapping_node_fields(self):
        node = parse_config("k:\n  j: 1\n").entries[0]
        self.assertTrue(node.is_mapping)
        self.assertIsNone(node.value)
        self.assertEqual(len(node.children), 1)


if __name__ == "__main__":
    unittest.main()

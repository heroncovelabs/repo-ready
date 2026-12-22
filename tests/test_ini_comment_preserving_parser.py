import unittest

from repo_ready.ini_comment_preserving_parser import (
    IniEntry,
    IniParseError,
    parse_ini,
)


class TestHappyPath(unittest.TestCase):
    def test_parses_sections_keys_and_values_in_order(self) -> None:
        entries = parse_ini("[core]\nname = repo\nversion = 1\n\n[extra]\nflag = on\n")
        self.assertEqual(
            entries,
            (
                IniEntry("core", "name", "repo", 2),
                IniEntry("core", "version", "1", 3),
                IniEntry("extra", "flag", "on", 6),
            ),
        )

    def test_records_line_numbers_across_blank_and_comment_lines(self) -> None:
        text = "# header\n\n[a]\n; note\n\nx = 1\n\n\ny = 2\n"
        entries = parse_ini(text)
        self.assertEqual([(e.key, e.line) for e in entries], [("x", 6), ("y", 9)])

    def test_colon_separator_is_accepted(self) -> None:
        self.assertEqual(parse_ini("[s]\nkey: value\n"), (IniEntry("s", "key", "value", 2),))

    def test_first_separator_wins_so_values_may_contain_the_other(self) -> None:
        self.assertEqual(
            parse_ini("[s]\nurl = http://host:80/x=y\nk: a=b\n"),
            (
                IniEntry("s", "url", "http://host:80/x=y", 2),
                IniEntry("s", "k", "a=b", 3),
            ),
        )

    def test_whitespace_around_key_and_value_is_stripped(self) -> None:
        self.assertEqual(
            parse_ini("[ s ]\nkey   =   spaced value   \n"),
            (IniEntry("s", "key", "spaced value", 2),),
        )

    def test_empty_value_is_allowed(self) -> None:
        self.assertEqual(parse_ini("[s]\nkey =\n"), (IniEntry("s", "key", "", 2),))

    def test_empty_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_ini(""), ())

    def test_only_comments_and_sections_yield_no_entries(self) -> None:
        self.assertEqual(parse_ini("# c\n; d\n[empty]\n"), ())

    def test_comment_prefix_must_start_the_line(self) -> None:
        self.assertEqual(
            parse_ini("[s]\nkey = a # not a comment\n"),
            (IniEntry("s", "key", "a # not a comment", 2),),
        )

    def test_indented_continuation_lines_join_the_value(self) -> None:
        entries = parse_ini("[s]\nitems = one\n    two\n\tthree\nnext = 4\n")
        self.assertEqual(
            entries,
            (
                IniEntry("s", "items", "one\ntwo\nthree", 2),
                IniEntry("s", "next", "4", 5),
            ),
        )

    def test_continuation_may_follow_a_comment_line(self) -> None:
        self.assertEqual(
            parse_ini("[s]\nkey = a\n# note\n  b\n"),
            (IniEntry("s", "key", "a\nb", 2),),
        )

    def test_repeated_section_header_continues_the_section(self) -> None:
        entries = parse_ini("[s]\na = 1\n[t]\nb = 2\n[s]\nc = 3\n")
        self.assertEqual(
            [(e.section, e.key) for e in entries],
            [("s", "a"), ("t", "b"), ("s", "c")],
        )

    def test_same_key_in_different_sections_is_allowed(self) -> None:
        entries = parse_ini("[one]\nkey = 1\n[two]\nkey = 2\n")
        self.assertEqual(
            entries,
            (IniEntry("one", "key", "1", 2), IniEntry("two", "key", "2", 4)),
        )

    def test_keys_are_case_sensitive(self) -> None:
        entries = parse_ini("[s]\nKey = 1\nkey = 2\n")
        self.assertEqual([e.key for e in entries], ["Key", "key"])

    def test_same_key_name_with_different_case_is_not_a_duplicate(self) -> None:
        self.assertEqual(len(parse_ini("[s]\nA = 1\na = 2\n")), 2)

    def test_crlf_and_bare_cr_line_endings_are_supported(self) -> None:
        self.assertEqual(
            parse_ini("[s]\r\nkey = 1\r\nother = 2\r\n"),
            (IniEntry("s", "key", "1", 2), IniEntry("s", "other", "2", 3)),
        )
        self.assertEqual(
            parse_ini("[s]\rkey = 1\rother = 2"),
            (IniEntry("s", "key", "1", 2), IniEntry("s", "other", "2", 3)),
        )

    def test_leading_byte_order_mark_is_ignored(self) -> None:
        self.assertEqual(parse_ini("\ufeff[s]\nkey = 1\n"), (IniEntry("s", "key", "1", 2),))

    def test_output_is_deterministic(self) -> None:
        text = "[b]\nz = 1\n[a]\ny = 2\nx = 3\n"
        self.assertEqual(parse_ini(text), parse_ini(text))
        self.assertEqual(
            [(e.section, e.key) for e in parse_ini(text)],
            [("b", "z"), ("a", "y"), ("a", "x")],
        )

    def test_entries_are_immutable_records(self) -> None:
        entry = parse_ini("[s]\nkey = 1\n")[0]
        with self.assertRaises(AttributeError):
            entry.value = "changed"  # type: ignore[misc]


class TestDuplicateKeys(unittest.TestCase):
    def test_duplicate_key_in_same_section_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\nkey = 1\nkey = 2\n")
        self.assertEqual(ctx.exception.line, 3)
        self.assertIn("duplicate key 'key'", ctx.exception.message)
        self.assertIn("first defined at line 2", str(ctx.exception))

    def test_duplicate_detected_across_repeated_section_headers(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\nkey = 1\n[t]\nother = 2\n[s]\nkey = 3\n")
        self.assertEqual(ctx.exception.line, 6)

    def test_duplicate_key_with_colon_separator_is_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s]\nkey: 1\nkey = 2\n")

    def test_duplicate_is_reported_on_the_later_line_even_after_continuation(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\nkey = a\n  b\nkey = c\n")
        self.assertEqual(ctx.exception.line, 4)
        self.assertIn("first defined at line 2", str(ctx.exception))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"[s]\nk = v\n", 42, ["[s]"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                parse_ini(bad)  # type: ignore[arg-type]

    def test_key_before_any_section_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("key = 1\n[s]\n")
        self.assertEqual(ctx.exception.line, 1)
        self.assertIn("before any section", ctx.exception.message)

    def test_line_without_separator_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\nkey = 1\nnonsense\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_empty_key_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\n= value\n")
        self.assertEqual(ctx.exception.line, 2)
        self.assertIn("key is empty", ctx.exception.message)

    def test_colon_only_line_has_empty_key(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s]\n: value\n")

    def test_empty_section_name_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[   ]\nk = v\n")
        self.assertEqual(ctx.exception.line, 1)
        self.assertIn("section name is empty", ctx.exception.message)

    def test_unclosed_section_header_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s\nk = v\n")
        self.assertEqual(ctx.exception.line, 1)
        self.assertIn("malformed section header", ctx.exception.message)

    def test_trailing_text_after_section_header_is_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s] extra\nk = v\n")

    def test_nested_brackets_in_section_name_are_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[a[b]\nk = v\n")

    def test_indented_line_without_entry_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\n    orphan\n")
        self.assertEqual(ctx.exception.line, 2)
        self.assertIn("does not continue a value", ctx.exception.message)

    def test_indented_line_directly_after_section_is_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s]\n  [t]\nk = v\n")

    def test_error_is_a_value_error_with_line_in_message(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_ini("[s]\nbad line\n")
        self.assertIsInstance(ctx.exception, IniParseError)
        self.assertTrue(str(ctx.exception).startswith("line 2: "))


if __name__ == "__main__":
    unittest.main()

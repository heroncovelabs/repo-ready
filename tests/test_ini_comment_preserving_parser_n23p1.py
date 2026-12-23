import dataclasses
import textwrap
import unittest

from repo_ready.ini_comment_preserving_parser_n23p1 import (
    IniEntry,
    IniParseError,
    parse_ini,
)


class TestParseIniHappyPath(unittest.TestCase):
    def test_single_section_records_in_order_with_line_numbers(self) -> None:
        text = textwrap.dedent(
            """\
            [core]
            name = repo-ready
            version = 0.4.0
            """
        )
        self.assertEqual(
            parse_ini(text),
            (
                IniEntry(section="core", key="name", value="repo-ready", line=2),
                IniEntry(section="core", key="version", value="0.4.0", line=3),
            ),
        )

    def test_multiple_sections_keep_document_order(self) -> None:
        text = "[a]\nx = 1\n[b]\ny = 2\nz = 3\n"
        entries = parse_ini(text)
        self.assertEqual(
            [(e.section, e.key, e.value, e.line) for e in entries],
            [("a", "x", "1", 2), ("b", "y", "2", 4), ("b", "z", "3", 5)],
        )

    def test_colon_separator_is_accepted(self) -> None:
        entries = parse_ini("[s]\nhost: example.com\n")
        self.assertEqual(entries[0].key, "host")
        self.assertEqual(entries[0].value, "example.com")

    def test_first_separator_wins_so_values_may_contain_the_other(self) -> None:
        entries = parse_ini("[s]\nurl = http://host:8080/path?a=b\nk: v=w\n")
        self.assertEqual(entries[0].key, "url")
        self.assertEqual(entries[0].value, "http://host:8080/path?a=b")
        self.assertEqual(entries[1].key, "k")
        self.assertEqual(entries[1].value, "v=w")

    def test_whitespace_around_names_and_values_is_stripped(self) -> None:
        entries = parse_ini("[  spaced  ]\n   key   =   value with spaces   \n")
        self.assertEqual(entries[0].section, "spaced")
        self.assertEqual(entries[0].key, "key")
        self.assertEqual(entries[0].value, "value with spaces")

    def test_empty_value_is_allowed(self) -> None:
        entries = parse_ini("[s]\nempty =\n")
        self.assertEqual(entries[0].value, "")

    def test_value_keeps_inline_hash_and_quotes_verbatim(self) -> None:
        entries = parse_ini('[s]\nmsg = "hi" # not stripped\n')
        self.assertEqual(entries[0].value, '"hi" # not stripped')

    def test_crlf_line_endings_give_correct_line_numbers(self) -> None:
        entries = parse_ini("[s]\r\na = 1\r\n\r\nb = 2\r\n")
        self.assertEqual([(e.key, e.line) for e in entries], [("a", 2), ("b", 4)])

    def test_comments_and_blank_lines_are_skipped_but_counted(self) -> None:
        text = "# top comment\n\n[s]\n; semi comment\n   # indented comment\n\nk = v\n"
        entries = parse_ini(text)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].line, 7)

    def test_indented_comment_markers_are_comments(self) -> None:
        entries = parse_ini("[s]\n    ; indented\n\t# tab indented\nk = v\n")
        self.assertEqual([e.key for e in entries], ["k"])

    def test_same_key_in_different_sections_is_not_a_duplicate(self) -> None:
        entries = parse_ini("[a]\nk = 1\n[b]\nk = 2\n")
        self.assertEqual([(e.section, e.value) for e in entries], [("a", "1"), ("b", "2")])

    def test_reopened_section_shares_duplicate_scope(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[a]\nk = 1\n[b]\nj = 2\n[a]\nk = 3\n")
        self.assertIn("line 6", str(ctx.exception))
        self.assertIn("line 2", str(ctx.exception))

    def test_keys_are_case_sensitive(self) -> None:
        entries = parse_ini("[s]\nKey = 1\nkey = 2\n")
        self.assertEqual([e.key for e in entries], ["Key", "key"])

    def test_empty_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_ini(""), ())

    def test_comments_only_yields_no_entries(self) -> None:
        self.assertEqual(parse_ini("# nothing\n; here\n"), ())

    def test_section_without_keys_yields_no_entries(self) -> None:
        self.assertEqual(parse_ini("[empty]\n"), ())

    def test_result_is_a_tuple(self) -> None:
        self.assertIsInstance(parse_ini("[s]\nk = v\n"), tuple)

    def test_parsing_is_deterministic(self) -> None:
        text = "[a]\nx = 1\n[b]\ny = 2\n"
        self.assertEqual(parse_ini(text), parse_ini(text))


class TestIniEntry(unittest.TestCase):
    def test_entry_is_frozen(self) -> None:
        entry = IniEntry(section="s", key="k", value="v", line=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "other"  # type: ignore[misc]

    def test_entries_compare_by_value(self) -> None:
        self.assertEqual(
            IniEntry(section="s", key="k", value="v", line=1),
            IniEntry(section="s", key="k", value="v", line=1),
        )


class TestParseIniErrors(unittest.TestCase):
    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"[s]\nk = v\n", 42, ["[s]", "k = v"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_ini(bad)  # type: ignore[arg-type]

    def test_error_type_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(IniParseError, ValueError))

    def test_key_before_any_section_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("k = v\n[s]\n")
        self.assertIn("line 1", str(ctx.exception))
        self.assertIn("before any section", str(ctx.exception))

    def test_unclosed_section_header_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s\nk = v\n")
        self.assertIn("line 1", str(ctx.exception))
        self.assertIn("not closed", str(ctx.exception))

    def test_section_header_with_trailing_text_is_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s] trailing\nk = v\n")

    def test_empty_section_name_is_rejected(self) -> None:
        for header in ("[]", "[   ]"):
            with self.subTest(header=header):
                with self.assertRaises(IniParseError) as ctx:
                    parse_ini(f"{header}\n")
                self.assertIn("section name is empty", str(ctx.exception))

    def test_line_without_separator_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\njust text\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("expected 'key = value'", str(ctx.exception))

    def test_empty_key_is_rejected(self) -> None:
        for line in ("= value", "   : value", " = "):
            with self.subTest(line=line):
                with self.assertRaises(IniParseError) as ctx:
                    parse_ini(f"[s]\n{line}\n")
                self.assertIn("key is empty", str(ctx.exception))

    def test_duplicate_key_in_same_section_is_rejected(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\nk = 1\nother = x\nk = 2\n")
        message = str(ctx.exception)
        self.assertIn("line 4", message)
        self.assertIn("'k'", message)
        self.assertIn("'s'", message)
        self.assertIn("first defined on line 2", message)

    def test_duplicate_detected_across_separator_styles(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("[s]\nk = 1\nk: 2\n")

    def test_duplicate_error_reports_first_line_past_comments_and_blanks(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("[s]\n\n# c\nk: 1\n\nk = 2\n")
        self.assertIn("line 6", str(ctx.exception))
        self.assertIn("first defined on line 4", str(ctx.exception))

    def test_error_reports_first_problem_only(self) -> None:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini("bad line\n[s\n")
        self.assertIn("line 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

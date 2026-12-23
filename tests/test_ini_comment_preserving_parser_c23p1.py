import unittest

from repo_ready.ini_comment_preserving_parser_c23p1 import (
    GLOBAL_SECTION,
    IniEntry,
    IniParseError,
    parse_ini,
)


class ParseIniHappyPathTestCase(unittest.TestCase):
    def test_sections_keys_and_line_numbers_in_order(self) -> None:
        text = "[server]\nhost = example.org\nport=8080\n\n[client]\nretries: 3\n"
        self.assertEqual(
            parse_ini(text),
            [
                IniEntry("server", "host", "example.org", 2),
                IniEntry("server", "port", "8080", 3),
                IniEntry("client", "retries", "3", 6),
            ],
        )

    def test_empty_and_blank_text_yield_no_entries(self) -> None:
        self.assertEqual(parse_ini(""), [])
        self.assertEqual(parse_ini("\n  \n\t\n"), [])

    def test_keys_before_first_section_use_global_section(self) -> None:
        entries = parse_ini("name = root\n[a]\nname = child\n")
        self.assertEqual(GLOBAL_SECTION, "")
        self.assertEqual(
            [(e.section, e.key, e.value) for e in entries],
            [("", "name", "root"), ("a", "name", "child")],
        )

    def test_comments_directly_above_key_are_attached(self) -> None:
        text = "[db]\n# primary host\n  ; do not change\nhost = db1\nport = 5432\n"
        entries = parse_ini(text)
        self.assertEqual(entries[0].comments, ("# primary host", "; do not change"))
        self.assertEqual(entries[1].comments, ())

    def test_blank_line_detaches_comment_block(self) -> None:
        entries = parse_ini("# orphan\n\nkey = 1\n")
        self.assertEqual(entries, [IniEntry("", "key", "1", 3)])

    def test_section_header_detaches_comment_block(self) -> None:
        entries = parse_ini("# about section\n[s]\nkey = 1\n")
        self.assertEqual(entries[0].comments, ())

    def test_trailing_comments_are_not_entries(self) -> None:
        self.assertEqual(parse_ini("a = 1\n# trailing\n"), [IniEntry("", "a", "1", 1)])

    def test_splits_on_first_delimiter_and_keeps_rest_of_value(self) -> None:
        entries = parse_ini("url = http://h:80/?q=1\ntime: 12:30=x\n")
        self.assertEqual(
            [(e.key, e.value) for e in entries],
            [("url", "http://h:80/?q=1"), ("time", "12:30=x")],
        )

    def test_value_may_be_empty_and_inline_markers_are_verbatim(self) -> None:
        entries = parse_ini("empty =\ncolor = #fff ; note\n")
        self.assertEqual(entries[0].value, "")
        self.assertEqual(entries[1].value, "#fff ; note")

    def test_whitespace_is_stripped_around_names(self) -> None:
        entries = parse_ini("  [  my section ]  \n\t key name  =  spaced value \n")
        self.assertEqual(entries, [IniEntry("my section", "key name", "spaced value", 2)])

    def test_crlf_and_cr_line_endings(self) -> None:
        entries = parse_ini("[s]\r\na = 1\r\rb = 2")
        self.assertEqual([(e.key, e.line) for e in entries], [("a", 2), ("b", 4)])

    def test_reopened_section_and_case_sensitive_keys(self) -> None:
        entries = parse_ini("[s]\nKey = 1\n[t]\nkey = 2\n[s]\nkey = 3\n")
        self.assertEqual(
            [(e.section, e.key, e.line) for e in entries],
            [("s", "Key", 2), ("t", "key", 4), ("s", "key", 6)],
        )

    def test_same_key_in_different_sections_is_allowed(self) -> None:
        entries = parse_ini("k = 0\n[a]\nk = 1\n[b]\nk = 2\n")
        self.assertEqual([e.section for e in entries], ["", "a", "b"])

    def test_output_is_deterministic(self) -> None:
        text = "[b]\nz = 1\n[a]\ny = 2\n"
        self.assertEqual(parse_ini(text), parse_ini(text))
        self.assertEqual([e.section for e in parse_ini(text)], ["b", "a"])

    def test_entries_are_immutable(self) -> None:
        entry = parse_ini("a = 1\n")[0]
        with self.assertRaises(AttributeError):
            entry.value = "2"  # type: ignore[misc]


class ParseIniErrorTestCase(unittest.TestCase):
    def assert_parse_error(self, text: str, line: int, fragment: str) -> IniParseError:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini(text)
        error = ctx.exception
        self.assertEqual(error.line, line)
        self.assertIn(fragment, error.message)
        self.assertTrue(str(error).startswith(f"line {line}: "))
        return error

    def test_duplicate_key_in_same_section(self) -> None:
        error = self.assert_parse_error("[s]\na = 1\nb = 2\na = 3\n", 4, "duplicate key 'a'")
        self.assertIn("first defined on line 2", error.message)

    def test_duplicate_key_in_reopened_section(self) -> None:
        self.assert_parse_error("[s]\na = 1\n[t]\n[s]\na = 2\n", 5, "in section 's'")

    def test_duplicate_key_in_global_section(self) -> None:
        self.assert_parse_error("a = 1\na: 2\n", 2, "in section ''")

    def test_line_without_delimiter(self) -> None:
        self.assert_parse_error("[s]\njust text\n", 2, "expected 'key = value'")

    def test_empty_key(self) -> None:
        self.assert_parse_error("[s]\n = value\n", 2, "empty key")

    def test_unterminated_section_header(self) -> None:
        self.assert_parse_error("[s\n", 1, "unterminated section header")

    def test_empty_section_name(self) -> None:
        self.assert_parse_error("a = 1\n[  ]\n", 2, "empty section name")

    def test_nested_brackets_in_section_name(self) -> None:
        self.assert_parse_error("[a[b]]\n", 1, "invalid section name")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_ini("oops\n")

    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (b"a = 1", None, ["a = 1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_ini(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

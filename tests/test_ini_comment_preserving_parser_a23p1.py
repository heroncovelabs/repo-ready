import unittest

from repo_ready.ini_comment_preserving_parser_a23p1 import IniParseError, IniRecord, parse_ini


class TestParseIniHappyPath(unittest.TestCase):
    def test_single_entry(self) -> None:
        self.assertEqual(
            parse_ini("[core]\nname = demo\n"),
            [IniRecord(section="core", key="name", value="demo", line=2)],
        )

    def test_order_is_source_order_across_sections(self) -> None:
        text = "[b]\nz = 1\n[a]\ny = 2\nx = 3\n"
        records = parse_ini(text)
        self.assertEqual([(r.section, r.key) for r in records], [("b", "z"), ("a", "y"), ("a", "x")])
        self.assertEqual([r.line for r in records], [2, 4, 5])

    def test_colon_separator(self) -> None:
        self.assertEqual(
            parse_ini("[s]\nkey: value\n"),
            [IniRecord(section="s", key="key", value="value", line=2)],
        )

    def test_first_separator_wins(self) -> None:
        self.assertEqual(parse_ini("[s]\nurl = http://x:8080\n")[0].value, "http://x:8080")
        self.assertEqual(parse_ini("[s]\na:b=c\n")[0], IniRecord(section="s", key="a", value="b=c", line=2))

    def test_whitespace_is_stripped(self) -> None:
        self.assertEqual(
            parse_ini("[  core  ]\n   key   =   spaced value   \n"),
            [IniRecord(section="core", key="key", value="spaced value", line=2)],
        )

    def test_empty_value_is_allowed(self) -> None:
        self.assertEqual(parse_ini("[s]\nkey =\n")[0].value, "")

    def test_comments_and_blank_lines_keep_line_numbers(self) -> None:
        text = "# header\n\n[s]\n; note\n   # indented note\na = 1\n\nb = 2\n"
        records = parse_ini(text)
        self.assertEqual([(r.key, r.line) for r in records], [("a", 6), ("b", 8)])

    def test_value_may_contain_comment_characters(self) -> None:
        self.assertEqual(parse_ini("[s]\na = x # y\n")[0].value, "x # y")

    def test_repeated_header_reopens_section(self) -> None:
        records = parse_ini("[s]\na = 1\n[t]\nb = 2\n[s]\nc = 3\n")
        self.assertEqual([(r.section, r.key, r.line) for r in records], [("s", "a", 2), ("t", "b", 4), ("s", "c", 6)])

    def test_same_key_in_different_sections_is_allowed(self) -> None:
        records = parse_ini("[a]\nname = 1\n[b]\nname = 2\n")
        self.assertEqual([(r.section, r.value) for r in records], [("a", "1"), ("b", "2")])

    def test_keys_are_case_sensitive(self) -> None:
        records = parse_ini("[s]\nKey = 1\nkey = 2\n")
        self.assertEqual([r.key for r in records], ["Key", "key"])

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_ini(""), [])
        self.assertEqual(parse_ini("# only\n; comments\n\n"), [])
        self.assertEqual(parse_ini("[empty]\n"), [])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            parse_ini("[s]\r\na = 1\r\nb = 2\r\n"),
            [
                IniRecord(section="s", key="a", value="1", line=2),
                IniRecord(section="s", key="b", value="2", line=3),
            ],
        )

    def test_record_is_frozen(self) -> None:
        record = parse_ini("[s]\na = 1\n")[0]
        with self.assertRaises(AttributeError):
            record.value = "2"  # type: ignore[misc]

    def test_output_is_deterministic(self) -> None:
        text = "[s]\na = 1\n[t]\nb = 2\n"
        self.assertEqual(parse_ini(text), parse_ini(text))


class TestParseIniErrors(unittest.TestCase):
    def assertParseError(self, text: str, line: int) -> IniParseError:
        with self.assertRaises(IniParseError) as ctx:
            parse_ini(text)
        self.assertEqual(ctx.exception.line, line)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIn(f"line {line}:", str(ctx.exception))
        return ctx.exception

    def test_duplicate_key_in_same_section(self) -> None:
        error = self.assertParseError("[s]\na = 1\nb = 2\na = 3\n", 4)
        self.assertIn("duplicate key 'a'", error.message)
        self.assertIn("first defined on line 2", error.message)

    def test_duplicate_across_reopened_section(self) -> None:
        self.assertParseError("[s]\na = 1\n[t]\n[s]\na = 2\n", 5)

    def test_duplicate_after_whitespace_normalisation(self) -> None:
        self.assertParseError("[s]\n  a  = 1\na=2\n", 3)

    def test_key_before_any_section(self) -> None:
        self.assertParseError("a = 1\n[s]\n", 1)

    def test_empty_section_name(self) -> None:
        self.assertParseError("[s]\na = 1\n[ ]\n", 3)

    def test_unclosed_section_header(self) -> None:
        self.assertParseError("[s\na = 1\n", 1)

    def test_empty_key(self) -> None:
        self.assertParseError("[s]\n = value\n", 2)
        self.assertParseError("[s]\n: value\n", 2)

    def test_line_without_separator(self) -> None:
        self.assertParseError("[s]\njust words\n", 2)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_ini(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_ini(b"[s]\na = 1\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

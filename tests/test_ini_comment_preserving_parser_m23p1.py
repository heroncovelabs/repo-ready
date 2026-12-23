import dataclasses
import unittest

from repo_ready.ini_comment_preserving_parser_m23p1 import (
    DuplicateKeyError,
    IniComment,
    IniDocument,
    IniParseError,
    IniRecord,
    parse_ini,
)


class TestRecords(unittest.TestCase):
    def test_records_keep_order_and_line_numbers(self) -> None:
        text = "root = 1\n\n[zeta]\nb = 2\na: 3\n\n[alpha]\nc=4\n"

        self.assertEqual(
            parse_ini(text).records,
            (
                IniRecord("", "root", "1", 1),
                IniRecord("zeta", "b", "2", 4),
                IniRecord("zeta", "a", "3", 5),
                IniRecord("alpha", "c", "4", 8),
            ),
        )

    def test_documents_without_records(self) -> None:
        for text in ("", "\n\n", "  \t ", "\ufeff", "[empty]\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_ini(text), IniDocument((), ()))

    def test_whitespace_is_stripped(self) -> None:
        document = parse_ini("  [ my section ]  \n\t my key \t=  spaced  value  \n")

        self.assertEqual(document.records, (IniRecord("my section", "my key", "spaced  value", 2),))

    def test_value_splits_at_first_delimiter_only(self) -> None:
        document = parse_ini("url = http://x/?a=b\ntime: 10:30\nempty =\n")

        self.assertEqual(
            [(r.key, r.value) for r in document.records],
            [("url", "http://x/?a=b"), ("time", "10:30"), ("empty", "")],
        )

    def test_quotes_and_comment_markers_stay_in_values(self) -> None:
        document = parse_ini('a = "x" ; y # z\nb = [not a section]\n')

        self.assertEqual(
            [r.value for r in document.records], ['"x" ; y # z', "[not a section]"]
        )
        self.assertEqual(document.comments, ())

    def test_every_newline_style(self) -> None:
        document = parse_ini("a=1\r\nb=2\rc=3\nd=4")

        self.assertEqual([r.line for r in document.records], [1, 2, 3, 4])

    def test_other_control_characters_do_not_split_lines(self) -> None:
        document = parse_ini("a=x\x0cy\u2028z\nb=2\n")

        self.assertEqual(document.records[0].value, "x\x0cy\u2028z")
        self.assertEqual(document.records[1].line, 2)

    def test_leading_byte_order_mark_is_ignored(self) -> None:
        self.assertEqual(parse_ini("\ufeff[s]\nk=v").records, (IniRecord("s", "k", "v", 2),))

    def test_result_is_deterministic_and_immutable(self) -> None:
        text = "# c\n[s]\nk=v\n"
        document = parse_ini(text)

        self.assertEqual(document, parse_ini(text))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            document.records[0].value = "other"


class TestComments(unittest.TestCase):
    def test_comments_keep_text_and_line_numbers(self) -> None:
        document = parse_ini("; top\n  # indented  \n[s] ; header\nk=v\n#k=other\n")

        self.assertEqual(
            document.comments,
            (
                IniComment("; top", 1),
                IniComment("# indented", 2),
                IniComment("; header", 3),
                IniComment("#k=other", 5),
            ),
        )
        self.assertEqual(document.records, (IniRecord("s", "k", "v", 4),))


class TestDuplicateKeys(unittest.TestCase):
    def assert_duplicate(self, text: str, section: str, first_line: int, line: int) -> None:
        with self.assertRaises(DuplicateKeyError) as caught:
            parse_ini(text)
        error = caught.exception
        self.assertEqual(
            (error.section, error.key, error.first_line, error.line),
            (section, "k", first_line, line),
        )

    def test_duplicate_in_section(self) -> None:
        self.assert_duplicate("[s]\nk=1\n\n k : 1\n", "s", 2, 4)

    def test_duplicate_before_first_section(self) -> None:
        self.assert_duplicate("k=1\nk=2", "", 1, 2)

    def test_duplicate_across_reopened_section(self) -> None:
        self.assert_duplicate("[s]\nk=1\n[t]\n[ s ]\nk=2\n", "s", 2, 5)

    def test_message_names_both_lines(self) -> None:
        with self.assertRaisesRegex(
            IniParseError, r"^line 2: duplicate key 'k' in section '' \(first defined on line 1\)$"
        ):
            parse_ini("k=1\nk=2")

    def test_same_key_in_different_sections_or_case_is_allowed(self) -> None:
        document = parse_ini("k=0\n[s]\nk=1\nK=2\n[S]\nk=3\n")

        self.assertEqual([r.value for r in document.records], ["0", "1", "2", "3"])


class TestInvalidInput(unittest.TestCase):
    def test_malformed_lines(self) -> None:
        cases = {
            "[open": "malformed section header",
            "[a[b]]": "malformed section header",
            "[]": "empty section name",
            "[   ]": "empty section name",
            "[s] junk": "unexpected text after section header",
            "[s] = 1": "unexpected text after section header",
            "novalue": "expected 'key = value'",
            "= v": "empty key",
            ": v": "empty key",
            "a=\0": "NUL character",
        }
        for bad, message in cases.items():
            with self.subTest(bad=bad):
                with self.assertRaises(IniParseError) as caught:
                    parse_ini(f"ok=1\n{bad}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertIn(message, str(caught.exception))

    def test_indented_continuation_is_rejected(self) -> None:
        with self.assertRaises(IniParseError):
            parse_ini("k = one\n    two\n")

    def test_non_string_input(self) -> None:
        for value in (None, b"k=v", 1, ["k=v"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_ini(value)


if __name__ == "__main__":
    unittest.main()

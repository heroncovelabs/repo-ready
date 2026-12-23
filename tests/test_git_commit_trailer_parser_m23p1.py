import unittest

from repo_ready.git_commit_trailer_parser_m23p1 import (
    Trailer,
    parse_trailers,
    trailer_values,
)


class TestParseTrailers(unittest.TestCase):
    def test_parses_final_paragraph_in_order(self) -> None:
        message = (
            "Fix parser\n\nExplain the change.\n\n"
            "Signed-off-by: Ada <ada@example.com>\n"
            "Co-authored-by: Bob <bob@example.com>\n"
        )
        self.assertEqual(
            parse_trailers(message),
            [
                Trailer("Signed-off-by", "Ada <ada@example.com>"),
                Trailer("Co-authored-by", "Bob <bob@example.com>"),
            ],
        )

    def test_ignores_body_colons(self) -> None:
        message = (
            "feat: add thing\n\nNote: this is body text.\n\n"
            "Reviewed-by: Ada\n"
        )
        self.assertEqual(parse_trailers(message), [Trailer("Reviewed-by", "Ada")])

    def test_earlier_trailer_like_paragraph_is_ignored(self) -> None:
        message = "Subject\n\nFixes: 1\n\nPlain closing prose."
        self.assertEqual(parse_trailers(message), [])

    def test_subject_is_never_a_trailer(self) -> None:
        for message in ("fix: thing", "\n\nfix: thing\n\n", "fix: a\nAcked-by: b"):
            with self.subTest(message=message):
                self.assertEqual(parse_trailers(message), [])

    def test_mixed_final_paragraph_is_prose(self) -> None:
        for block in (
            "See the notes: below\nAcked-by: Ada",
            "Acked-by: Ada\nand some prose",
            "  indented: first",
            "BREAKING CHANGE: removed",
            "https://example.com/issue/1",
        ):
            with self.subTest(block=block):
                self.assertEqual(parse_trailers(f"Subject\n\n{block}"), [])

    def test_unfolds_continuation_lines(self) -> None:
        message = "Subject\n\nHelped-by: Ada\n  with the\n\ttests\nFixes: 2"
        self.assertEqual(
            parse_trailers(message),
            [Trailer("Helped-by", "Ada with the tests"), Trailer("Fixes", "2")],
        )

    def test_value_may_contain_colons_or_be_empty(self) -> None:
        message = "Subject\n\nLink : https://example.com/a:b\nAcked-by:"
        self.assertEqual(
            parse_trailers(message),
            [
                Trailer("Link", "https://example.com/a:b"),
                Trailer("Acked-by", ""),
            ],
        )

    def test_cherry_pick_note_is_allowed(self) -> None:
        message = (
            "Subject\n\nSigned-off-by: Ada\n"
            "(cherry picked from commit 0a1b2c3)\n"
        )
        self.assertEqual(parse_trailers(message), [Trailer("Signed-off-by", "Ada")])

    def test_handles_crlf_bom_and_whitespace_only_separators(self) -> None:
        message = "\ufeffSubject\r\n \t\r\nAcked-by: Ada\r\n\r\n"
        self.assertEqual(parse_trailers(message), [Trailer("Acked-by", "Ada")])

    def test_empty_message(self) -> None:
        self.assertEqual(parse_trailers(""), [])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_trailers(b"Subject")  # type: ignore[arg-type]


class TestTrailerValues(unittest.TestCase):
    def test_matches_key_case_insensitively_and_keeps_duplicates(self) -> None:
        message = "S\n\nco-authored-by: A\nCo-Authored-By: B\nAcked-by: C"
        self.assertEqual(trailer_values(message, "Co-authored-by"), ["A", "B"])

    def test_missing_key(self) -> None:
        self.assertEqual(trailer_values("S\n\nAcked-by: C", "Fixes"), [])


if __name__ == "__main__":
    unittest.main()

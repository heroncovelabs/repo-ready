import dataclasses
import unittest

from repo_ready.git_commit_trailer_parser import CommitTrailer, parse_commit_trailers

SIGNED = CommitTrailer("Signed-off-by", "Ada <ada@example.com>")


def _message(*final_lines: str) -> str:
    return "subject\n\nbody text\n\n" + "\n".join(final_lines) + "\n"


class TestParseCommitTrailers(unittest.TestCase):
    def test_parses_trailers_in_order_and_keeps_duplicates(self) -> None:
        message = _message(
            "Co-authored-by: Bob <bob@example.com>",
            "Co-authored-by: Cy <cy@example.com>",
            "Signed-off-by: Ada <ada@example.com>",
        )
        self.assertEqual(
            parse_commit_trailers(message),
            (
                CommitTrailer("Co-authored-by", "Bob <bob@example.com>"),
                CommitTrailer("Co-authored-by", "Cy <cy@example.com>"),
                SIGNED,
            ),
        )

    def test_body_colons_are_ignored(self) -> None:
        message = (
            "fix: subject\n\nNote: not a trailer\nsee: this\n\n"
            "Signed-off-by: Ada <ada@example.com>"
        )
        self.assertEqual(parse_commit_trailers(message), (SIGNED,))

    def test_earlier_trailers_are_ignored_when_body_follows(self) -> None:
        message = "subject\n\nSigned-off-by: Ada <ada@example.com>\n\nMore prose."
        self.assertEqual(parse_commit_trailers(message), ())

    def test_messages_without_a_body_have_no_trailers(self) -> None:
        for message in (
            "",
            "\n \n",
            "fix: subject",
            "Signed-off-by: Ada",
            "\n\nsubject\nSigned-off-by: Ada\n\n",
        ):
            with self.subTest(message=message):
                self.assertEqual(parse_commit_trailers(message), ())

    def test_blank_line_variants_and_newline_styles(self) -> None:
        for message in (
            "s\n\nSigned-off-by: Ada <ada@example.com>\n\n\n",
            "s\r\n\r\nSigned-off-by: Ada <ada@example.com>\r\n",
            "s\r\rSigned-off-by: Ada <ada@example.com>\r",
            "s\n \t\nSigned-off-by: Ada <ada@example.com>",
        ):
            with self.subTest(message=message):
                self.assertEqual(parse_commit_trailers(message), (SIGNED,))

    def test_value_whitespace_colons_and_separator_spacing(self) -> None:
        message = _message("Link:  https://example.com/a:b  ", "Fixes :#12", "Empty:")
        self.assertEqual(
            parse_commit_trailers(message),
            (
                CommitTrailer("Link", "https://example.com/a:b"),
                CommitTrailer("Fixes", "#12"),
                CommitTrailer("Empty", ""),
            ),
        )

    def test_continuation_lines_are_unfolded(self) -> None:
        message = _message("Reviewed-by:", "  Ada", "\t<ada@example.com>", "Bug: 1")
        self.assertEqual(
            parse_commit_trailers(message),
            (
                CommitTrailer("Reviewed-by", "Ada <ada@example.com>"),
                CommitTrailer("Bug", "1"),
            ),
        )

    def test_prose_in_final_paragraph_rejects_the_block(self) -> None:
        for lines in (
            ("This explains the change: in detail.",),
            ("Fixes: 1", "and some prose"),
            ("  indented: line", "Bug: 1"),
            ("https://example.com/page",),
            ("BREAKING CHANGE: removed",),
            (": no key",),
            ("-flag: value",),
        ):
            with self.subTest(lines=lines):
                self.assertEqual(parse_commit_trailers(_message(*lines)), ())

    def test_git_generated_line_tolerates_some_prose(self) -> None:
        message = _message(
            "[ada: rebased]", "one", "two", "Signed-off-by: Ada <ada@example.com>"
        )
        self.assertEqual(parse_commit_trailers(message), (SIGNED,))

    def test_git_generated_line_needs_a_quarter_of_trailers(self) -> None:
        message = _message("a", "b", "c", "d", "Signed-off-by: Ada <ada@example.com>")
        self.assertEqual(parse_commit_trailers(message), ())

    def test_continuation_of_prose_counts_as_prose(self) -> None:
        message = _message(
            "a", " b", " c", " d", "Signed-off-by: Ada <ada@example.com>"
        )
        self.assertEqual(parse_commit_trailers(message), ())

    def test_cherry_pick_line_is_allowed_but_not_returned(self) -> None:
        cherry = "(cherry picked from commit 0123abc)"
        message = _message("Signed-off-by: Ada <ada@example.com>", cherry)
        self.assertEqual(parse_commit_trailers(message), (SIGNED,))
        self.assertEqual(parse_commit_trailers(_message(cherry)), ())

    def test_is_deterministic(self) -> None:
        message = _message("B: 2", "A: 1")
        first = parse_commit_trailers(message)
        self.assertEqual(first, parse_commit_trailers(message))
        self.assertEqual([t.key for t in first], ["B", "A"])

    def test_trailer_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SIGNED.value = "x"  # type: ignore[misc]

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 1, b"s\n\nA: 1", ["A: 1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_trailers(bad)  # type: ignore[arg-type]

    def test_nul_character_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_trailers("s\n\nA: 1\x00")


if __name__ == "__main__":
    unittest.main()

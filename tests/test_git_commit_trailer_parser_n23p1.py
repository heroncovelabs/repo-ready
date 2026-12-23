import dataclasses
import unittest

from repo_ready.git_commit_trailer_parser_n23p1 import Trailer, parse_trailers

SIGNED = Trailer("Signed-off-by", "Ada Lovelace <ada@example.com>")
COAUTHOR = Trailer("Co-authored-by", "Grace Hopper <grace@example.com>")


class TestTrailerDataclass(unittest.TestCase):
    def test_trailer_is_frozen(self) -> None:
        trailer = Trailer("Fixes", "#12")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trailer.value = "#13"  # type: ignore[misc]


class TestParseTrailersHappyPath(unittest.TestCase):
    def test_signed_off_and_co_authored(self) -> None:
        message = (
            "Add parser\n"
            "\n"
            "Body text here.\n"
            "\n"
            "Signed-off-by: Ada Lovelace <ada@example.com>\n"
            "Co-authored-by: Grace Hopper <grace@example.com>\n"
        )
        self.assertEqual(parse_trailers(message), (SIGNED, COAUTHOR))

    def test_body_colons_are_ignored(self) -> None:
        message = (
            "Subject: not a trailer\n"
            "\n"
            "Note: this paragraph has a colon but is not final.\n"
            "Reviewed-by: nobody\n"
            "\n"
            "Signed-off-by: Ada Lovelace <ada@example.com>\n"
        )
        self.assertEqual(parse_trailers(message), (SIGNED,))

    def test_trailers_in_subject_paragraph_are_ignored(self) -> None:
        message = "Fixes: crash\n\nSigned-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), (Trailer("Signed-off-by", "Ada"),))

    def test_order_is_preserved_and_duplicates_kept(self) -> None:
        message = (
            "Subject\n\n"
            "Acked-by: B\n"
            "Acked-by: A\n"
            "Acked-by: B\n"
        )
        self.assertEqual(
            parse_trailers(message),
            (
                Trailer("Acked-by", "B"),
                Trailer("Acked-by", "A"),
                Trailer("Acked-by", "B"),
            ),
        )

    def test_token_spelling_is_preserved_and_case_sensitive(self) -> None:
        message = "Subject\n\nsigned-off-by: x\nSIGNED-OFF-BY: y\n"
        self.assertEqual(
            parse_trailers(message),
            (Trailer("signed-off-by", "x"), Trailer("SIGNED-OFF-BY", "y")),
        )

    def test_token_may_contain_digits(self) -> None:
        message = "Subject\n\nR3viewed-by: x\n"
        self.assertEqual(parse_trailers(message), (Trailer("R3viewed-by", "x"),))

    def test_value_whitespace_is_stripped(self) -> None:
        message = "Subject\n\nFixes:    #42   \t\n"
        self.assertEqual(parse_trailers(message), (Trailer("Fixes", "#42"),))

    def test_empty_value_is_allowed(self) -> None:
        message = "Subject\n\nReviewed-by:\n"
        self.assertEqual(parse_trailers(message), (Trailer("Reviewed-by", ""),))

    def test_continuation_lines_are_folded(self) -> None:
        message = (
            "Subject\n"
            "\n"
            "Reported-by: Someone Long\n"
            "  <someone@example.com>\n"
            "\tand more\n"
            "Fixes: #1\n"
        )
        self.assertEqual(
            parse_trailers(message),
            (
                Trailer("Reported-by", "Someone Long <someone@example.com> and more"),
                Trailer("Fixes", "#1"),
            ),
        )

    def test_continuation_with_empty_first_value(self) -> None:
        message = "Subject\n\nNotes:\n  first part\n"
        self.assertEqual(parse_trailers(message), (Trailer("Notes", "first part"),))

    def test_crlf_and_cr_line_endings(self) -> None:
        crlf = "Subject\r\n\r\nBody: x\r\n\r\nSigned-off-by: Ada\r\n"
        cr = "Subject\r\rSigned-off-by: Ada\r"
        self.assertEqual(parse_trailers(crlf), (Trailer("Signed-off-by", "Ada"),))
        self.assertEqual(parse_trailers(cr), (Trailer("Signed-off-by", "Ada"),))

    def test_multiple_blank_lines_before_final_paragraph(self) -> None:
        message = "Subject\n\n\n\nSigned-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), (Trailer("Signed-off-by", "Ada"),))

    def test_trailing_whitespace_only_lines_are_ignored(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada\n   \n\t\n"
        self.assertEqual(parse_trailers(message), (Trailer("Signed-off-by", "Ada"),))

    def test_no_trailing_newline(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada"
        self.assertEqual(parse_trailers(message), (Trailer("Signed-off-by", "Ada"),))

    def test_value_containing_colons(self) -> None:
        message = "Subject\n\nLink: https://example.com/x:1\n"
        self.assertEqual(
            parse_trailers(message), (Trailer("Link", "https://example.com/x:1"),)
        )


class TestParseTrailersRejectedBlocks(unittest.TestCase):
    def test_prose_in_final_paragraph_means_no_trailers(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada\nThis line is prose.\n"
        self.assertEqual(parse_trailers(message), ())

    def test_colon_line_in_final_paragraph_is_a_trailer(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada\nNote: kept as trailer\n"
        self.assertEqual(
            parse_trailers(message),
            (Trailer("Signed-off-by", "Ada"), Trailer("Note", "kept as trailer")),
        )

    def test_continuation_before_first_trailer_is_rejected(self) -> None:
        message = "Subject\n\n  indented text\nSigned-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), ())

    def test_token_with_space_is_rejected(self) -> None:
        message = "Subject\n\nSigned off by: Ada\n"
        self.assertEqual(parse_trailers(message), ())

    def test_token_starting_with_hyphen_is_rejected(self) -> None:
        message = "Subject\n\n-Signed-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), ())

    def test_line_without_colon_is_rejected(self) -> None:
        message = "Subject\n\nSigned-off-by Ada\n"
        self.assertEqual(parse_trailers(message), ())

    def test_non_ascii_token_is_rejected(self) -> None:
        message = "Subject\n\nSïgned-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), ())


class TestParseTrailersBoundaries(unittest.TestCase):
    def test_single_paragraph_has_no_trailers(self) -> None:
        self.assertEqual(parse_trailers("Signed-off-by: Ada"), ())

    def test_subject_only_with_trailing_newlines(self) -> None:
        self.assertEqual(parse_trailers("Subject\n\n"), ())

    def test_empty_and_whitespace_messages(self) -> None:
        for message in ("", "\n", "   \n\t\n\r\n"):
            self.assertEqual(parse_trailers(message), ())

    def test_leading_blank_lines_do_not_create_paragraph(self) -> None:
        self.assertEqual(parse_trailers("\n\nSigned-off-by: Ada"), ())

    def test_final_paragraph_only_trailer_line_after_subject(self) -> None:
        self.assertEqual(parse_trailers("S\n\nA: 1"), (Trailer("A", "1"),))


class TestParseTrailersErrors(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"Subject\n\nSigned-off-by: Ada", 1):
            with self.assertRaises(TypeError):
                parse_trailers(bad)  # type: ignore[arg-type]

    def test_nul_character_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_trailers("Subject\n\nSigned-off-by: A\x00da\n")

    def test_deterministic(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada\nCo-authored-by: Grace\n"
        self.assertEqual(parse_trailers(message), parse_trailers(message))


if __name__ == "__main__":
    unittest.main()

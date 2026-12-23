import unittest

from repo_ready.git_commit_trailer_parser_c23p1 import (
    Trailer,
    get_trailer_values,
    parse_trailers,
)

MESSAGE = """Fix the frobnicator

The widget broke when: the input was empty.
Reason: nobody checked.

Signed-off-by: Ada Lovelace <ada@example.com>
Co-authored-by: Alan Turing <alan@example.com>
"""


class TestParseTrailers(unittest.TestCase):
    def test_parses_final_paragraph_trailers(self) -> None:
        self.assertEqual(
            parse_trailers(MESSAGE),
            [
                Trailer("Signed-off-by", "Ada Lovelace <ada@example.com>"),
                Trailer("Co-authored-by", "Alan Turing <alan@example.com>"),
            ],
        )

    def test_body_colons_are_ignored(self) -> None:
        keys = [trailer.key for trailer in parse_trailers(MESSAGE)]
        self.assertNotIn("Reason", keys)
        self.assertNotIn("The widget broke when", keys)

    def test_trailer_like_body_paragraph_not_final_is_ignored(self) -> None:
        message = "Subject\n\nReviewed-by: Someone\n\nPlain closing words.\n"
        self.assertEqual(parse_trailers(message), [])

    def test_subject_only_has_no_trailers(self) -> None:
        self.assertEqual(parse_trailers("fix: typo in README"), [])
        self.assertEqual(parse_trailers("Signed-off-by: Ada\nAcked-by: Bob\n"), [])

    def test_empty_and_blank_messages(self) -> None:
        self.assertEqual(parse_trailers(""), [])
        self.assertEqual(parse_trailers("\n \n\t\n"), [])

    def test_mixed_final_paragraph_is_not_a_trailer_block(self) -> None:
        message = "Subject\n\nSigned-off-by: Ada\nthanks for the review\n"
        self.assertEqual(parse_trailers(message), [])

    def test_key_with_space_is_not_a_trailer(self) -> None:
        message = "Subject\n\nSigned off by: Ada\n"
        self.assertEqual(parse_trailers(message), [])

    def test_space_before_colon_is_not_a_trailer(self) -> None:
        message = "Subject\n\nSigned-off-by : Ada\n"
        self.assertEqual(parse_trailers(message), [])

    def test_continuation_lines_are_folded(self) -> None:
        message = (
            "Subject\n\n"
            "Fixes: a long description\n"
            "  that wraps onto\n"
            "\tseveral lines\n"
            "Signed-off-by: Ada\n"
        )
        self.assertEqual(
            parse_trailers(message),
            [
                Trailer("Fixes", "a long description that wraps onto several lines"),
                Trailer("Signed-off-by", "Ada"),
            ],
        )

    def test_leading_continuation_line_rejects_block(self) -> None:
        message = "Subject\n\n  indented text\nSigned-off-by: Ada\n"
        self.assertEqual(parse_trailers(message), [])

    def test_duplicate_keys_preserve_order(self) -> None:
        message = "Subject\n\nSigned-off-by: A\nAcked-by: B\nSigned-off-by: C\n"
        self.assertEqual(
            parse_trailers(message),
            [
                Trailer("Signed-off-by", "A"),
                Trailer("Acked-by", "B"),
                Trailer("Signed-off-by", "C"),
            ],
        )

    def test_values_are_stripped_and_may_be_empty(self) -> None:
        message = "Subject\n\nChange-Id:   I1234abcd   \nCc:\n"
        self.assertEqual(
            parse_trailers(message),
            [Trailer("Change-Id", "I1234abcd"), Trailer("Cc", "")],
        )

    def test_value_may_contain_colons(self) -> None:
        message = "Subject\n\nLink: https://example.com/a:b\n"
        self.assertEqual(
            parse_trailers(message), [Trailer("Link", "https://example.com/a:b")]
        )

    def test_crlf_and_cr_line_endings(self) -> None:
        crlf = MESSAGE.replace("\n", "\r\n")
        cr = MESSAGE.replace("\n", "\r")
        self.assertEqual(parse_trailers(crlf), parse_trailers(MESSAGE))
        self.assertEqual(parse_trailers(cr), parse_trailers(MESSAGE))

    def test_trailing_blank_lines_and_whitespace_paragraph_separator(self) -> None:
        message = "Subject\n   \nSigned-off-by: Ada  \n\n\n  \n"
        self.assertEqual(parse_trailers(message), [Trailer("Signed-off-by", "Ada")])

    def test_key_case_is_preserved(self) -> None:
        message = "Subject\n\nsigned-OFF-by: Ada\n"
        self.assertEqual(parse_trailers(message), [Trailer("signed-OFF-by", "Ada")])

    def test_deterministic(self) -> None:
        self.assertEqual(parse_trailers(MESSAGE), parse_trailers(MESSAGE))

    def test_trailer_is_immutable(self) -> None:
        trailer = parse_trailers(MESSAGE)[0]
        with self.assertRaises(AttributeError):
            trailer.key = "Other"  # type: ignore[misc]

    def test_non_str_message_raises(self) -> None:
        for bad in (None, b"Subject\n\nSigned-off-by: Ada", 42, ["x"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_trailers(bad)  # type: ignore[arg-type]


class TestGetTrailerValues(unittest.TestCase):
    def test_case_insensitive_lookup(self) -> None:
        trailers = parse_trailers(
            "Subject\n\nSigned-off-by: A\nAcked-by: B\nsigned-off-by: C\n"
        )
        self.assertEqual(get_trailer_values(trailers, "SIGNED-OFF-BY"), ["A", "C"])
        self.assertEqual(get_trailer_values(trailers, "acked-by"), ["B"])

    def test_missing_key_returns_empty(self) -> None:
        self.assertEqual(get_trailer_values(parse_trailers(MESSAGE), "Fixes"), [])
        self.assertEqual(get_trailer_values([], "Fixes"), [])

    def test_invalid_key_raises_value_error(self) -> None:
        for bad in ("", "Signed off by", "Key:", "-leading", "Ünïcode", "Acked-by\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    get_trailer_values([], bad)

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            get_trailer_values([], None)  # type: ignore[arg-type]

    def test_non_trailer_item_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            get_trailer_values([("Signed-off-by", "Ada")], "Signed-off-by")  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()

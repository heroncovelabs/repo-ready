import unittest

from repo_ready.git_commit_trailer_parser_a23p1 import (
    Trailer,
    get_trailer_values,
    parse_trailers,
)


class TestParseTrailers(unittest.TestCase):
    def test_basic(self) -> None:
        msg = "Fix bug\n\nBody text.\n\nSigned-off-by: A <a@x.io>\nCo-authored-by: B <b@x.io>\n"
        self.assertEqual(
            parse_trailers(msg),
            [Trailer("Signed-off-by", "A <a@x.io>"), Trailer("Co-authored-by", "B <b@x.io>")],
        )

    def test_body_colons_ignored(self) -> None:
        msg = "Subject: x\n\nNote: this is body\nMore: text\n\nReviewed-by: C\n"
        self.assertEqual(parse_trailers(msg), [Trailer("Reviewed-by", "C")])

    def test_body_paragraph_not_final_is_ignored(self) -> None:
        msg = "Subject\n\nKey: value\n\nplain final paragraph\n"
        self.assertEqual(parse_trailers(msg), [])

    def test_mixed_final_paragraph_rejected(self) -> None:
        msg = "Subject\n\nKey: value\nnot a trailer\n"
        self.assertEqual(parse_trailers(msg), [])

    def test_subject_only(self) -> None:
        self.assertEqual(parse_trailers("Fix: thing\n"), [])

    def test_empty(self) -> None:
        self.assertEqual(parse_trailers(""), [])
        self.assertEqual(parse_trailers("\n\n  \n"), [])

    def test_continuation(self) -> None:
        msg = "S\n\nKey: line one\n  line two\nOther: v\n"
        self.assertEqual(parse_trailers(msg), [Trailer("Key", "line one\nline two"), Trailer("Other", "v")])

    def test_leading_continuation_rejected(self) -> None:
        self.assertEqual(parse_trailers("S\n\n  cont\nKey: v\n"), [])

    def test_crlf_and_trailing_blank_lines(self) -> None:
        self.assertEqual(parse_trailers("S\r\n\r\nKey: v\r\n\r\n\r\n"), [Trailer("Key", "v")])

    def test_comments_skipped(self) -> None:
        self.assertEqual(parse_trailers("S\n\nKey: v\n# comment\n"), [Trailer("Key", "v")])

    def test_invalid_key(self) -> None:
        self.assertEqual(parse_trailers("S\n\nbad key: v\n"), [])
        self.assertEqual(parse_trailers("S\n\n: v\n"), [])

    def test_empty_value_and_duplicates(self) -> None:
        msg = "S\n\nKey:\nKey: a\n"
        self.assertEqual(parse_trailers(msg), [Trailer("Key", ""), Trailer("Key", "a")])

    def test_value_with_colon(self) -> None:
        self.assertEqual(parse_trailers("S\n\nLink: http://x/y\n"), [Trailer("Link", "http://x/y")])

    def test_deterministic(self) -> None:
        msg = "S\n\nA: 1\nB: 2\n"
        self.assertEqual(parse_trailers(msg), parse_trailers(msg))

    def test_type_error(self) -> None:
        for bad in (None, 5, b"x", ["a"]):
            with self.assertRaises(TypeError):
                parse_trailers(bad)  # type: ignore[arg-type]


class TestGetTrailerValues(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        msg = "S\n\nCo-authored-by: A\nco-authored-by: B\nOther: C\n"
        self.assertEqual(get_trailer_values(msg, "CO-AUTHORED-BY"), ["A", "B"])
        self.assertEqual(get_trailer_values(msg, "Missing"), [])

    def test_bad_key(self) -> None:
        for bad in ("", "  ", None, 3):
            with self.assertRaises(ValueError):
                get_trailer_values("S\n\nA: 1\n", bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

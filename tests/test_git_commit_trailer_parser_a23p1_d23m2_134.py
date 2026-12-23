import pytest

from repo_ready.git_commit_trailer_parser_a23p1_d23m2_134 import Trailer, parse_trailers


def test_single_signed_off_by_trailer() -> None:
    message = "Fix parser\n\nLonger body.\n\nSigned-off-by: Ada <ada@example.com>"
    assert parse_trailers(message) == (
        Trailer(key="Signed-off-by", value="Ada <ada@example.com>"),
    )


def test_multiple_trailers_keep_message_order() -> None:
    message = (
        "Add feature\n\n"
        "Body text.\n\n"
        "Co-authored-by: Bob <bob@example.com>\n"
        "Signed-off-by: Ada <ada@example.com>\n"
        "Reviewed-by: Cy <cy@example.com>"
    )
    assert parse_trailers(message) == (
        Trailer(key="Co-authored-by", value="Bob <bob@example.com>"),
        Trailer(key="Signed-off-by", value="Ada <ada@example.com>"),
        Trailer(key="Reviewed-by", value="Cy <cy@example.com>"),
    )


def test_body_colons_are_ignored() -> None:
    message = (
        "Subject: with colon\n\n"
        "Note: this line is body text\n"
        "Warning: also body\n\n"
        "Signed-off-by: Ada"
    )
    assert parse_trailers(message) == (Trailer(key="Signed-off-by", value="Ada"),)


def test_final_paragraph_with_prose_line_has_no_trailers() -> None:
    message = "Subject\n\nSigned-off-by: Ada\n\nThis is prose: not a trailer"
    assert parse_trailers(message) == ()


def test_prose_line_with_spaces_before_colon_rejects_block() -> None:
    message = "Subject\n\nSigned-off-by: Ada\nsome words: here"
    assert parse_trailers(message) == ()


def test_single_paragraph_message_has_no_trailers() -> None:
    assert parse_trailers("Signed-off-by: Ada") == ()


def test_subject_only_message_has_no_trailers() -> None:
    assert parse_trailers("Subject line") == ()


def test_empty_message_has_no_trailers() -> None:
    assert parse_trailers("") == ()


def test_whitespace_only_message_has_no_trailers() -> None:
    assert parse_trailers("   \n\n  \n") == ()


def test_continuation_line_joins_previous_value() -> None:
    message = "Subject\n\nSigned-off-by: Ada\n   <ada@example.com>"
    assert parse_trailers(message) == (
        Trailer(key="Signed-off-by", value="Ada <ada@example.com>"),
    )


def test_continuation_before_any_trailer_has_no_trailers() -> None:
    message = "Subject\n\n  orphan continuation\nSigned-off-by: Ada"
    assert parse_trailers(message) == ()


def test_tab_indented_continuation_is_accepted() -> None:
    message = "Subject\n\nAcked-by: Ada\n\tfrom review"
    assert parse_trailers(message) == (Trailer(key="Acked-by", value="Ada from review"),)


def test_colon_without_space_splits_key_and_value() -> None:
    message = "Subject\n\nReviewed-by:Cy"
    assert parse_trailers(message) == (Trailer(key="Reviewed-by", value="Cy"),)


def test_empty_value_is_kept() -> None:
    message = "Subject\n\nReviewed-by:"
    assert parse_trailers(message) == (Trailer(key="Reviewed-by", value=""),)


def test_trailing_whitespace_is_stripped() -> None:
    message = "Subject\n\nSigned-off-by: Ada   \n"
    assert parse_trailers(message) == (Trailer(key="Signed-off-by", value="Ada"),)


def test_key_case_is_preserved() -> None:
    message = "Subject\n\nsigned-off-by: Ada"
    assert parse_trailers(message) == (Trailer(key="signed-off-by", value="Ada"),)


def test_git_comment_lines_are_dropped() -> None:
    message = "Subject\n# comment: ignored\n\nSigned-off-by: Ada\n# trailing comment"
    assert parse_trailers(message) == (Trailer(key="Signed-off-by", value="Ada"),)


def test_multiple_blank_lines_before_final_paragraph() -> None:
    message = "Subject\n\n\n\nSigned-off-by: Ada"
    assert parse_trailers(message) == (Trailer(key="Signed-off-by", value="Ada"),)


def test_trailing_blank_lines_after_trailers_are_ignored() -> None:
    message = "Subject\n\nSigned-off-by: Ada\n\n\n"
    assert parse_trailers(message) == (Trailer(key="Signed-off-by", value="Ada"),)


def test_non_final_paragraph_trailers_are_not_returned() -> None:
    message = "Subject\n\nSigned-off-by: Early\n\nBody after."
    assert parse_trailers(message) == ()


def test_key_must_start_with_letter() -> None:
    message = "Subject\n\n1-bad: value"
    assert parse_trailers(message) == ()


def test_crlf_line_endings_are_supported() -> None:
    message = "Subject\r\n\r\nSigned-off-by: Ada\r\nReviewed-by: Cy\r\n"
    assert parse_trailers(message) == (
        Trailer(key="Signed-off-by", value="Ada"),
        Trailer(key="Reviewed-by", value="Cy"),
    )


@pytest.mark.parametrize("bad", [None, 1, b"Subject\n\nSigned-off-by: Ada"])
def test_non_string_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        parse_trailers(bad)  # type: ignore[arg-type]

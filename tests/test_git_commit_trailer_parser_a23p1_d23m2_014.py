import pytest

from repo_ready.git_commit_trailer_parser_a23p1_d23m2_014 import (
    Trailer,
    get_trailer_values,
    parse_trailers,
)


def test_parses_trailers_from_final_paragraph() -> None:
    message = (
        "Fix parser crash\n"
        "\n"
        "Explain the change.\n"
        "\n"
        "Signed-off-by: Alice <alice@example.com>\n"
        "Co-authored-by: Bob <bob@example.com>\n"
    )
    assert parse_trailers(message) == [
        Trailer("Signed-off-by", "Alice <alice@example.com>"),
        Trailer("Co-authored-by", "Bob <bob@example.com>"),
    ]


def test_ignores_colons_in_body() -> None:
    message = (
        "docs: update readme\n"
        "\n"
        "Note: this is body text, not a trailer.\n"
        "See: also this line.\n"
        "\n"
        "Reviewed-by: Carol <carol@example.com>\n"
    )
    assert parse_trailers(message) == [
        Trailer("Reviewed-by", "Carol <carol@example.com>"),
    ]


def test_body_like_final_paragraph_is_not_a_trailer_block() -> None:
    message = (
        "Subject\n"
        "\n"
        "Fixes: the bug described below\n"
        "This sentence makes the paragraph prose.\n"
    )
    assert parse_trailers(message) == []


def test_subject_only_message_has_no_trailers() -> None:
    assert parse_trailers("Signed-off-by: Alice <alice@example.com>") == []


def test_empty_and_blank_messages() -> None:
    assert parse_trailers("") == []
    assert parse_trailers("\n \n\t\n") == []


def test_message_without_trailers() -> None:
    assert parse_trailers("Subject\n\nJust a body paragraph.\n") == []


def test_trailing_blank_lines_and_crlf() -> None:
    message = "Subject\r\n\r\nAcked-by: Dan\r\nTested-by: Eve\r\n\r\n\r\n"
    assert parse_trailers(message) == [
        Trailer("Acked-by", "Dan"),
        Trailer("Tested-by", "Eve"),
    ]


def test_whitespace_only_line_separates_paragraphs() -> None:
    message = "Subject\n   \nKey: value\n"
    assert parse_trailers(message) == [Trailer("Key", "value")]


def test_continuation_lines_are_folded() -> None:
    message = (
        "Subject\n"
        "\n"
        "Link: https://example.com/a\n"
        "  /very/long/path\n"
        "\tsecond-part\n"
        "Signed-off-by: Alice\n"
    )
    assert parse_trailers(message) == [
        Trailer("Link", "https://example.com/a /very/long/path second-part"),
        Trailer("Signed-off-by", "Alice"),
    ]


def test_leading_continuation_line_is_rejected() -> None:
    assert parse_trailers("Subject\n\n  indented\nKey: value\n") == []


def test_value_whitespace_and_empty_value() -> None:
    message = "Subject\n\nKey:    padded value   \nEmpty:\n"
    assert parse_trailers(message) == [
        Trailer("Key", "padded value"),
        Trailer("Empty", ""),
    ]


def test_value_may_contain_colons() -> None:
    message = "Subject\n\nLink: https://example.com:8080/x\n"
    assert parse_trailers(message) == [
        Trailer("Link", "https://example.com:8080/x"),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "Signed off by: Alice",
        "-Leading-dash: x",
        "Key : value",
        ": no key",
        "Under_score: x",
    ],
)
def test_invalid_trailer_keys_reject_block(line: str) -> None:
    assert parse_trailers(f"Subject\n\nAcked-by: Dan\n{line}\n") == []


def test_duplicate_keys_preserve_order() -> None:
    message = (
        "Subject\n\n"
        "Co-authored-by: Bob\n"
        "Signed-off-by: Alice\n"
        "Co-authored-by: Carol\n"
    )
    assert [t.key for t in parse_trailers(message)] == [
        "Co-authored-by",
        "Signed-off-by",
        "Co-authored-by",
    ]


def test_output_is_deterministic() -> None:
    message = "Subject\n\nBody\n\nA: 1\nB: 2\n"
    assert parse_trailers(message) == parse_trailers(message)


def test_trailer_is_immutable() -> None:
    trailer = Trailer("Key", "value")
    with pytest.raises(AttributeError):
        trailer.key = "Other"  # type: ignore[misc]


def test_get_trailer_values_is_case_insensitive() -> None:
    message = (
        "Subject\n\n"
        "Co-authored-by: Bob\n"
        "Signed-off-by: Alice\n"
        "co-authored-BY: Carol\n"
    )
    assert get_trailer_values(message, "Co-Authored-By") == ["Bob", "Carol"]
    assert get_trailer_values(message, "Signed-off-by") == ["Alice"]
    assert get_trailer_values(message, "Reviewed-by") == []


@pytest.mark.parametrize("value", [None, 42, b"Subject\n\nKey: v", ["x"]])
def test_parse_trailers_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError, match="message must be a str"):
        parse_trailers(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["", "has space", "colon:", "-dash", "under_score", "Key\n"])
def test_get_trailer_values_rejects_invalid_key(key: str) -> None:
    with pytest.raises(ValueError, match="invalid trailer key"):
        get_trailer_values("Subject\n\nKey: v\n", key)


def test_get_trailer_values_rejects_non_string_arguments() -> None:
    with pytest.raises(TypeError, match="key must be a str"):
        get_trailer_values("Subject\n\nKey: v\n", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="message must be a str"):
        get_trailer_values(None, "Key")  # type: ignore[arg-type]

"""Tests for the basic vCard field parser."""

from __future__ import annotations

import pytest

from repo_ready.vcard_basic_field_parser_c23p1 import (
    SUPPORTED_VERSIONS,
    VCard,
    VCardError,
    parse_vcard,
    parse_vcards,
    unfold_lines,
)


def _card(*lines: str, sep: str = "\r\n") -> str:
    return sep.join(["BEGIN:VCARD", *lines, "END:VCARD"]) + sep


# --- unfold_lines -----------------------------------------------------------


def test_unfold_joins_space_continuation() -> None:
    assert unfold_lines("FN:Jo\n hn\n") == ["FN:John"]


def test_unfold_joins_tab_continuation() -> None:
    assert unfold_lines("FN:Jo\n\thn") == ["FN:John"]


def test_unfold_removes_only_one_whitespace_character() -> None:
    assert unfold_lines("NOTE:a\n  b") == ["NOTE:a b"]


def test_unfold_handles_crlf_and_bare_cr() -> None:
    assert unfold_lines("A:1\r\n 2\rB:3") == ["A:12", "B:3"]


def test_unfold_drops_blank_lines() -> None:
    assert unfold_lines("A:1\n\n\nB:2\n") == ["A:1", "B:2"]


def test_unfold_empty_text_returns_empty_list() -> None:
    assert unfold_lines("") == []


def test_unfold_rejects_leading_continuation() -> None:
    with pytest.raises(VCardError):
        unfold_lines(" FN:x")


def test_unfold_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        unfold_lines(b"FN:x")  # type: ignore[arg-type]


# --- parse_vcard happy paths ------------------------------------------------


def test_parses_basic_v3_card() -> None:
    text = _card("VERSION:3.0", "FN:Jane Doe", "ORG:Example Corp", "TEL:+1555", "EMAIL:j@example.com")
    assert parse_vcard(text) == VCard(
        fn="Jane Doe",
        org="Example Corp",
        tel=("+1555",),
        email=("j@example.com",),
    )


def test_parses_basic_v4_card() -> None:
    text = _card("VERSION:4.0", "FN:Jane Doe", "TEL;TYPE=work:tel:+1-555", "EMAIL;TYPE=work:j@x.org")
    card = parse_vcard(text)
    assert card.fn == "Jane Doe"
    assert card.tel == ("tel:+1-555",)
    assert card.email == ("j@x.org",)


def test_supported_versions_are_3_0_and_4_0() -> None:
    assert SUPPORTED_VERSIONS == frozenset({"3.0", "4.0"})


def test_missing_version_is_accepted() -> None:
    assert parse_vcard(_card("FN:No Version")).fn == "No Version"


def test_folded_fn_is_unfolded() -> None:
    text = _card("FN:Jane Mc", " Doe")
    assert parse_vcard(text).fn == "Jane McDoe"


def test_folded_email_with_tab_continuation() -> None:
    text = _card("EMAIL:jane.doe@", "\texample.com")
    assert parse_vcard(text).email == ("jane.doe@example.com",)


def test_multiple_tel_and_email_keep_source_order() -> None:
    text = _card(
        "TEL;TYPE=work:+1111",
        "TEL;TYPE=home:+2222",
        "EMAIL:a@x.com",
        "EMAIL:b@x.com",
    )
    card = parse_vcard(text)
    assert card.tel == ("+1111", "+2222")
    assert card.email == ("a@x.com", "b@x.com")


def test_property_names_are_case_insensitive() -> None:
    text = _card("fn:Lower", "Org:Acme", "tel:+1", "email:a@b.c")
    card = parse_vcard(text)
    assert (card.fn, card.org, card.tel, card.email) == ("Lower", "Acme", ("+1",), ("a@b.c",))


def test_property_group_prefix_is_ignored() -> None:
    text = _card("item1.TEL:+1", "item2.EMAIL;TYPE=work:a@b.c")
    card = parse_vcard(text)
    assert card.tel == ("+1",)
    assert card.email == ("a@b.c",)


def test_unsupported_properties_are_ignored() -> None:
    text = _card("NOTE:hello", "X-FOO:bar", "ADR:;;Street", "FN:Kept")
    assert parse_vcard(text) == VCard(fn="Kept")


def test_lf_line_endings_are_accepted() -> None:
    text = _card("FN:Lf", sep="\n")
    assert parse_vcard(text).fn == "Lf"


def test_empty_card_yields_empty_fields() -> None:
    assert parse_vcard(_card()) == VCard()


def test_parse_is_deterministic() -> None:
    text = _card("FN:Same", "TEL:+1", "EMAIL:a@b.c")
    assert parse_vcard(text) == parse_vcard(text)


def test_surrounding_blank_lines_are_allowed() -> None:
    assert parse_vcard("\n\n" + _card("FN:Pad") + "\n").fn == "Pad"


# --- value handling ---------------------------------------------------------


def test_fn_first_non_empty_value_wins() -> None:
    assert parse_vcard(_card("FN:", "FN:Second", "FN:Third")).fn == "Second"


def test_empty_fn_is_none() -> None:
    assert parse_vcard(_card("FN:   ")).fn is None


def test_org_uses_first_structured_component() -> None:
    assert parse_vcard(_card("ORG:Acme;Sales;EMEA")).org == "Acme"


def test_org_with_empty_first_component_is_none() -> None:
    assert parse_vcard(_card("ORG:;Sales")).org is None


def test_escaped_semicolon_does_not_split_org() -> None:
    assert parse_vcard(_card(r"ORG:Acme\; Ltd;Sales")).org == "Acme; Ltd"


def test_text_escapes_are_decoded() -> None:
    card = parse_vcard(_card(r"FN:Doe\, Jane\nJr\\", r"ORG:A\,B"))
    assert card.fn == "Doe, Jane\nJr\\"
    assert card.org == "A,B"


def test_unknown_escape_is_kept_literally() -> None:
    assert parse_vcard(_card(r"FN:a\qb")).fn == r"a\qb"


def test_trailing_backslash_is_kept() -> None:
    assert parse_vcard(_card("FN:end\\")).fn == "end\\"


def test_value_may_contain_colons() -> None:
    assert parse_vcard(_card("FN:Time 10:30")).fn == "Time 10:30"


def test_quoted_parameter_may_contain_colon() -> None:
    text = _card('TEL;LABEL="a:b":+1555')
    assert parse_vcard(text).tel == ("+1555",)


def test_values_are_stripped() -> None:
    card = parse_vcard(_card("FN:  Spaced  ", "TEL:  +1  ", "EMAIL:\ta@b.c "))
    assert (card.fn, card.tel, card.email) == ("Spaced", ("+1",), ("a@b.c",))


def test_empty_tel_and_email_are_dropped() -> None:
    card = parse_vcard(_card("TEL:", "EMAIL:   ", "TEL:+1"))
    assert card.tel == ("+1",)
    assert card.email == ()


# --- parse_vcards -----------------------------------------------------------


def test_parse_vcards_multiple_blocks_in_order() -> None:
    text = _card("FN:One") + _card("FN:Two")
    assert [c.fn for c in parse_vcards(text)] == ["One", "Two"]


def test_parse_vcards_empty_text_returns_empty_list() -> None:
    assert parse_vcards("") == []


def test_parse_vcards_blank_only_returns_empty_list() -> None:
    assert parse_vcards("\n\r\n  \n") == []


def test_parse_vcards_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_vcards(None)  # type: ignore[arg-type]


# --- error paths ------------------------------------------------------------


def test_parse_vcard_rejects_no_card() -> None:
    with pytest.raises(VCardError, match="found 0"):
        parse_vcard("")


def test_parse_vcard_rejects_multiple_cards() -> None:
    with pytest.raises(VCardError, match="found 2"):
        parse_vcard(_card("FN:A") + _card("FN:B"))


def test_content_before_begin_is_rejected() -> None:
    with pytest.raises(VCardError):
        parse_vcards("FN:stray\n" + _card("FN:x"))


def test_content_after_end_is_rejected() -> None:
    with pytest.raises(VCardError):
        parse_vcards(_card("FN:x") + "FN:stray\n")


def test_begin_must_name_vcard() -> None:
    with pytest.raises(VCardError):
        parse_vcards("BEGIN:VCALENDAR\nEND:VCALENDAR\n")


def test_nested_begin_is_rejected() -> None:
    with pytest.raises(VCardError, match="nested"):
        parse_vcards("BEGIN:VCARD\nBEGIN:VCARD\nEND:VCARD\nEND:VCARD\n")


def test_end_must_match_begin() -> None:
    with pytest.raises(VCardError, match="END"):
        parse_vcards("BEGIN:VCARD\nFN:x\nEND:VCALENDAR\n")


def test_missing_end_is_rejected() -> None:
    with pytest.raises(VCardError, match="missing END"):
        parse_vcards("BEGIN:VCARD\nFN:x\n")


@pytest.mark.parametrize("version", ["2.1", "5.0", "", "3", "4.0.1"])
def test_unsupported_version_is_rejected(version: str) -> None:
    with pytest.raises(VCardError, match="unsupported vCard version"):
        parse_vcard(_card(f"VERSION:{version}", "FN:x"))


def test_line_without_colon_is_rejected() -> None:
    with pytest.raises(VCardError, match="':'"):
        parse_vcard(_card("FN Jane"))


def test_empty_property_name_is_rejected() -> None:
    with pytest.raises(VCardError, match="empty name"):
        parse_vcard(_card(":value"))


def test_error_message_does_not_echo_contact_data() -> None:
    with pytest.raises(VCardError) as info:
        parse_vcard(_card("secret-555-1234 no colon here"))
    assert "secret" not in str(info.value)


def test_vcard_error_is_value_error() -> None:
    assert issubclass(VCardError, ValueError)


def test_vcard_is_frozen() -> None:
    card = VCard(fn="x")
    with pytest.raises(AttributeError):
        card.fn = "y"  # type: ignore[misc]

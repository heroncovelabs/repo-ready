import dataclasses

import pytest

from repo_ready.bic_swift_code_parser_s23p1 import BicCode, is_valid_bic, parse_bic


def test_eleven_character_bic_fields():
    bic = parse_bic("DEUTDEFF500")
    assert isinstance(bic, BicCode)
    assert bic.code == "DEUTDEFF500"
    assert bic.bank_code == "DEUT"
    assert bic.country_code == "DE"
    assert bic.location_code == "FF"
    assert bic.branch_code == "500"
    assert bic.is_primary_office is False
    assert bic.is_eleven_character is True
    assert bic.is_test_bic is False
    assert bic.is_passive_participant is False
    assert bic.is_reverse_billing is False


def test_eight_character_bic_has_no_branch():
    bic = parse_bic("CHASUS33")
    assert bic.bank_code == "CHAS"
    assert bic.country_code == "US"
    assert bic.location_code == "33"
    assert bic.branch_code is None
    assert bic.is_primary_office is False
    assert bic.is_eleven_character is False


def test_primary_office_branch_xxx():
    bic = parse_bic("BOFAUS3NXXX")
    assert bic.branch_code == "XXX"
    assert bic.is_primary_office is True
    assert bic.is_eleven_character is True


def test_test_bic_flag_from_second_location_character():
    bic = parse_bic("BNPAFRPP")
    assert bic.location_code == "PP"
    assert bic.is_test_bic is False
    assert parse_bic("BNPAFRP0").is_test_bic is True


def test_passive_participant_flag():
    bic = parse_bic("ABCDUS31")
    assert bic.is_passive_participant is True
    assert bic.is_reverse_billing is False
    assert bic.is_test_bic is False


def test_reverse_billing_flag():
    bic = parse_bic("ABCDUS32")
    assert bic.is_reverse_billing is True
    assert bic.is_passive_participant is False
    assert bic.is_test_bic is False


def test_location_code_may_contain_digits_and_letters():
    bic = parse_bic("ABCDGBL2")
    assert bic.location_code == "L2"
    assert bic.is_reverse_billing is True
    assert parse_bic("ABCDGB2L").is_reverse_billing is False


def test_branch_code_may_contain_digits_and_letters():
    bic = parse_bic("ABCDGB2LA1B")
    assert bic.branch_code == "A1B"
    assert bic.is_primary_office is False


def test_lowercase_and_surrounding_whitespace_are_normalised():
    bic = parse_bic("  deutdeff500\t")
    assert bic.code == "DEUTDEFF500"
    assert bic.bank_code == "DEUT"


def test_parse_is_deterministic():
    assert parse_bic("DEUTDEFF500") == parse_bic("deutdeff500")


def test_result_is_frozen():
    bic = parse_bic("DEUTDEFF")
    with pytest.raises(dataclasses.FrozenInstanceError):
        bic.bank_code = "XXXX"  # type: ignore[misc]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "DEUTDEF",
        "DEUTDEFF5",
        "DEUTDEFF5000",
        "DEUTDEFF500X",
        "DEUTDEFFX",
    ],
)
def test_wrong_length_rejected(value):
    with pytest.raises(ValueError, match="8 or 11 characters"):
        parse_bic(value)


@pytest.mark.parametrize(
    "value",
    [
        "DEU1DEFF",  # digit in bank code
        "DEUTD1FF",  # digit in country code
        "DEUT-EFF",  # punctuation
        "DEUTDE F",  # internal whitespace
        "DEUTDEFF5_0",  # underscore in branch
        "DEUTDE F500",  # internal whitespace in 11-char form
    ],
)
def test_malformed_characters_rejected(value):
    with pytest.raises(ValueError, match="malformed BIC"):
        parse_bic(value)


@pytest.mark.parametrize("value", ["DEUTDEFFX00", "DEUTDEFFX01", "DEUTDEFFXYZ"])
def test_reserved_x_branch_rejected(value):
    with pytest.raises(ValueError, match="reserved"):
        parse_bic(value)


def test_xxx_branch_is_not_reserved():
    assert parse_bic("DEUTDEFFXXX").is_primary_office is True


@pytest.mark.parametrize("value", [None, 12345, b"DEUTDEFF", ["DEUTDEFF"], object()])
def test_non_string_input_raises_type_error(value):
    with pytest.raises(TypeError, match="must be a str"):
        parse_bic(value)


@pytest.mark.parametrize("value", ["DEUTDEFF", "DEUTDEFF500", " DEUTDEFF500 ", "chasus33"])
def test_is_valid_bic_accepts_well_formed(value):
    assert is_valid_bic(value) is True


@pytest.mark.parametrize("value", ["", "DEUT", "DEUTDEF", "DEU1DEFF", "DEUTDEFFX01", None, 42])
def test_is_valid_bic_rejects_invalid_without_raising(value):
    assert is_valid_bic(value) is False

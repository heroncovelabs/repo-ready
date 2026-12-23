import pytest

from repo_ready.soundex_phonetic_encoder_m23p1 import soundex


@pytest.mark.parametrize(
    "word, expected",
    [
        ("Robert", "R163"),
        ("Rupert", "R163"),
        ("Rubin", "R150"),
        ("Ashcraft", "A261"),
        ("Ashcroft", "A261"),
        ("Tymczak", "T522"),
        ("Pfister", "P236"),
        ("Honeyman", "H555"),
        ("Lee", "L000"),
        ("Gutierrez", "G362"),
        ("Jackson", "J250"),
        ("Washington", "W252"),
        ("Lloyd", "L300"),
    ],
)
def test_standard_examples(word: str, expected: str) -> None:
    assert soundex(word) == expected


def test_single_letter_is_padded() -> None:
    assert soundex("A") == "A000"
    assert soundex("b") == "B000"


def test_short_word_padded_with_zeros() -> None:
    assert soundex("Bo") == "B000"
    assert soundex("Ab") == "A100"


def test_exactly_four_characters_no_padding() -> None:
    assert soundex("Smith") == "S530"
    assert soundex("Bell") == "B400"


def test_truncates_to_four_characters() -> None:
    assert soundex("Euler") == "E460"
    assert soundex("Abcdefghijklmnop") == "A123"


def test_case_insensitive() -> None:
    assert soundex("robert") == soundex("ROBERT") == soundex("Robert") == "R163"


def test_same_code_merged_across_h_and_w() -> None:
    # S and C share code 2 and are separated only by H, so they merge.
    assert soundex("Ashcraft") == "A261"
    # S and C separated by W: W is transparent, so C is skipped; T gives 3.
    assert soundex("Swcat") == "S300"


def test_vowels_separate_equal_codes() -> None:
    # B-A-B: the vowel breaks the run so both B's are coded.
    assert soundex("Baba") == "B100"
    # B-B adjacent: merged into one code.
    assert soundex("Bbb") == "B000"


def test_first_letter_code_suppresses_following_same_code() -> None:
    # P and F share code 1, so the F after the initial P is skipped.
    assert soundex("Pfister") == "P236"
    assert soundex("Pf") == "P000"


def test_vowel_initial_has_no_code_to_suppress() -> None:
    assert soundex("Ellen") == "E450"
    assert soundex("Ohio") == "O000"


def test_y_separates_like_a_vowel() -> None:
    assert soundex("Yy") == "Y000"
    assert soundex("Tymczak") == "T522"


def test_all_letter_groups() -> None:
    # Each run of one code collapses to a single digit; the first letter's
    # own code suppresses an equal code right after it.
    assert soundex("Bfpv") == "B000"
    assert soundex("Cgjkqsxz") == "C000"
    assert soundex("Dt") == "D000"
    assert soundex("Lmnr") == "L560"
    assert soundex("Bcdl") == "B234"


@pytest.mark.parametrize("bad", [None, 123, b"Robert", ["Robert"], 1.5])
def test_non_string_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        soundex(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", "   ", "Ro bert", "R2D2", "Zoë", "x-ray", "Ro\n"])
def test_invalid_characters_or_empty_raise_value_error(bad: str) -> None:
    with pytest.raises(ValueError):
        soundex(bad)


def test_result_is_deterministic() -> None:
    first = [soundex(w) for w in ("Robert", "Rupert", "Tymczak")]
    second = [soundex(w) for w in ("Robert", "Rupert", "Tymczak")]
    assert first == second == ["R163", "R163", "T522"]

import pytest

from repo_ready.soundex_phonetic_encoder_a23p1 import soundex


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("Robert", "R163"),
        ("Rupert", "R163"),
        ("Rubin", "R150"),
        ("Ashcraft", "A261"),
        ("Tymczak", "T522"),
        ("Pfister", "P236"),
        ("Honeyman", "H555"),
        ("Gutierrez", "G362"),
        ("Williams", "W452"),
        ("Washington", "W252"),
    ],
)
def test_standard_examples(word: str, expected: str) -> None:
    assert soundex(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("A", "A000"),
        ("Lee", "L000"),
        ("Pf", "P000"),
        ("Ox", "O200"),
    ],
)
def test_short_words_are_zero_padded(word: str, expected: str) -> None:
    assert soundex(word) == expected


def test_result_is_always_four_characters() -> None:
    for word in ["a", "ab", "abc", "abcd", "abcdefghijklmnop", "Zz"]:
        code = soundex(word)
        assert len(code) == 4
        assert code[0] == word[0].upper()
        assert code[1:].isdigit()


def test_long_word_truncated_to_three_digits() -> None:
    assert soundex("Tymczakzzzzzz") == "T522"


def test_case_insensitive() -> None:
    assert soundex("robert") == soundex("ROBERT") == soundex("Robert") == "R163"
    assert soundex("aSHCRAFT") == "A261"


def test_deterministic_repeated_calls() -> None:
    results = {soundex("Gutierrez") for _ in range(50)}
    assert results == {"G362"}


def test_same_digit_adjacent_letters_coded_once() -> None:
    # B, F, P, V all map to 1; the leading B already holds that digit,
    # so none of the following 1s is repeated.
    assert soundex("Bfpv") == "B000"
    # C, K, S all map to 2; the leading C holds that digit.
    assert soundex("Cks") == "C000"


def test_first_letter_code_suppresses_following_same_digit() -> None:
    # P is coded 1; the following F (also 1) is not repeated.
    assert soundex("Pfister") == "P236"
    # B is coded 1; the following P (also 1) is not repeated, but X (2) and Z (2)
    # are separated by Y, so both are coded.
    assert soundex("Bpxyz") == "B220"


def test_vowels_separate_identical_codes() -> None:
    # C (2) and D (3) follow vowels and are both coded.
    assert soundex("Bacad") == "B230"
    # Z (2) follows the vowel A and is coded again after the first Z.
    assert soundex("Jazzy") == "J200"
    # The adjacent BB is coded once; the vowels around the Bs let the final T (3)
    # be coded again.
    assert soundex("Tabbata") == "T130"


def test_vowels_and_y_do_not_produce_digits() -> None:
    assert soundex("Aeiouy") == "A000"
    assert soundex("Yeats") == "Y320"


def test_h_and_w_do_not_separate_identical_codes() -> None:
    # S and C are both 2 and separated only by H, so C is dropped.
    assert soundex("Ashcraft") == "A261"
    # Same with W between S (2) and C (2): W is transparent, so C is dropped.
    assert soundex("Aswc") == "A200"


def test_h_and_w_are_skipped_when_leading_letters_are_repeated() -> None:
    assert soundex("Hhhhh") == "H000"


def test_ascii_letters_only_all_letters_accepted() -> None:
    assert soundex("qwertyuiopasdfghjklzxcvbnm") == soundex("QWERTYUIOPASDFGHJKLZXCVBNM")


@pytest.mark.parametrize("bad", [None, 123, 1.5, ["Robert"], b"Robert", object()])
def test_non_string_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        soundex(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " ",
        "Robert ",
        " Robert",
        "Rob ert",
        "R2bert",
        "Robert1",
        "O'Brien",
        "Smith-Jones",
        "Müller",
        "Ångström",
        "naïve",
        "\n",
        "\u00e9",
    ],
)
def test_invalid_characters_or_empty_raise_value_error(bad: str) -> None:
    with pytest.raises(ValueError):
        soundex(bad)

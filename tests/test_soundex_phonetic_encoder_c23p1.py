"""Tests for the American Soundex phonetic encoder."""

import unittest

from repo_ready.soundex_phonetic_encoder_c23p1 import SOUNDEX_LENGTH, soundex


class TestSoundexKnownCodes(unittest.TestCase):
    def test_reference_names(self) -> None:
        cases = {
            "Robert": "R163",
            "Rupert": "R163",
            "Rubin": "R150",
            "Tymczak": "T522",
            "Pfister": "P236",
            "Ashcraft": "A261",
            "Ashcroft": "A261",
            "Honeyman": "H555",
            "Washington": "W252",
            "Lee": "L000",
            "Gutierrez": "G362",
            "Jackson": "J250",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), expected)

    def test_similar_sounding_names_share_a_code(self) -> None:
        self.assertEqual(soundex("Smith"), soundex("Smyth"))
        self.assertEqual(soundex("Robert"), soundex("Rupert"))


class TestSoundexRules(unittest.TestCase):
    def test_result_is_always_four_characters(self) -> None:
        for word in ("A", "Ab", "Abcdefghijklmnopqrstuvwxyz", "Washington"):
            with self.subTest(word=word):
                self.assertEqual(len(soundex(word)), SOUNDEX_LENGTH)

    def test_single_letter_is_padded_with_zeros(self) -> None:
        self.assertEqual(soundex("a"), "A000")
        self.assertEqual(soundex("Z"), "Z000")

    def test_long_word_is_truncated(self) -> None:
        self.assertEqual(soundex("Bcdlmr"), "B234")

    def test_case_insensitive(self) -> None:
        self.assertEqual(soundex("robert"), "R163")
        self.assertEqual(soundex("ROBERT"), "R163")
        self.assertEqual(soundex("rObErT"), "R163")

    def test_vowels_only_after_first_letter(self) -> None:
        self.assertEqual(soundex("Aeiouy"), "A000")

    def test_adjacent_same_codes_collapse(self) -> None:
        self.assertEqual(soundex("Bbbb"), "B000")
        self.assertEqual(soundex("Ackc"), "A200")

    def test_first_letter_code_collapses_with_next(self) -> None:
        # P and F share code 1, so F is skipped after the initial P.
        self.assertEqual(soundex("Pfister"), "P236")

    def test_h_and_w_do_not_separate_same_codes(self) -> None:
        self.assertEqual(soundex("Ashcraft"), "A261")
        self.assertEqual(soundex("Bswz"), "B200")
        self.assertEqual(soundex("Bhb"), "B000")
        self.assertEqual(soundex("Behb"), "B100")

    def test_vowels_separate_same_codes(self) -> None:
        self.assertEqual(soundex("Tymczak"), "T522")
        self.assertEqual(soundex("Bsasa"), "B220")

    def test_first_letter_h_or_w_is_kept(self) -> None:
        self.assertEqual(soundex("Hhhh"), "H000")
        self.assertEqual(soundex("Wwr"), "W600")

    def test_deterministic(self) -> None:
        self.assertEqual(
            [soundex("Gutierrez") for _ in range(5)], ["G362"] * 5
        )


class TestSoundexInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 42, 3.5, b"Robert", ["Robert"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    soundex(value)  # type: ignore[arg-type]

    def test_empty_string_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            soundex("")

    def test_non_alphabetic_raises_value_error(self) -> None:
        for value in (" ", "Rob ert", "O'Brien", "Smith-Jones", "R2D2", "abc\n"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)

    def test_non_ascii_letters_raise_value_error(self) -> None:
        for value in ("Müller", "Ñandú", "Straße"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)


if __name__ == "__main__":
    unittest.main()

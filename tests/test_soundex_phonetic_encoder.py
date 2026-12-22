import string
import unittest

from repo_ready.soundex_phonetic_encoder import SOUNDEX_LENGTH, soundex


class TestKnownCodes(unittest.TestCase):
    def test_reference_examples(self) -> None:
        cases = {
            "Robert": "R163",
            "Rupert": "R163",
            "Rubin": "R150",
            "Ashcraft": "A261",
            "Ashcroft": "A261",
            "Tymczak": "T522",
            "Pfister": "P236",
            "Honeyman": "H555",
            "Washington": "W252",
            "Lee": "L000",
            "Gutierrez": "G362",
            "Jackson": "J250",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), expected)

    def test_similar_sounding_names_share_code(self) -> None:
        self.assertEqual(soundex("Smith"), soundex("Smyth"))
        self.assertEqual(soundex("Robert"), soundex("Rupert"))
        self.assertNotEqual(soundex("Robert"), soundex("Rubin"))


class TestRules(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        self.assertEqual(soundex("robert"), "R163")
        self.assertEqual(soundex("ROBERT"), "R163")
        self.assertEqual(soundex("rObErT"), "R163")

    def test_single_letter_is_padded(self) -> None:
        self.assertEqual(soundex("a"), "A000")
        self.assertEqual(soundex("B"), "B000")

    def test_vowels_only_after_first_letter(self) -> None:
        self.assertEqual(soundex("Aeiouy"), "A000")

    def test_long_word_is_truncated(self) -> None:
        self.assertEqual(soundex("Bcdlmr"), "B234")
        self.assertEqual(soundex("Bdlmrbdlmr"), "B345")

    def test_adjacent_same_digits_collapse(self) -> None:
        self.assertEqual(soundex("Bbbb"), "B000")
        self.assertEqual(soundex("Ackx"), "A200")

    def test_first_letter_digit_suppresses_following_duplicate(self) -> None:
        self.assertEqual(soundex("Pfister"), "P236")
        self.assertEqual(soundex("Bfv"), "B000")

    def test_h_and_w_do_not_separate_duplicates(self) -> None:
        self.assertEqual(soundex("Ashcraft"), "A261")
        self.assertEqual(soundex("Bswz"), "B200")
        self.assertEqual(soundex("Shs"), "S000")

    def test_vowels_separate_duplicates(self) -> None:
        self.assertEqual(soundex("Tymczak"), "T522")
        self.assertEqual(soundex("Bsas"), "B220")
        self.assertEqual(soundex("Sas"), "S200")

    def test_every_letter_digit_mapping(self) -> None:
        groups = {
            "1": "BFPV",
            "2": "CGJKQSXZ",
            "3": "DT",
            "4": "L",
            "5": "MN",
            "6": "R",
        }
        for digit, letters in groups.items():
            for letter in letters:
                with self.subTest(letter=letter):
                    self.assertEqual(soundex("A" + letter), f"A{digit}00")
        for letter in "AEIOUYHW":
            with self.subTest(letter=letter):
                self.assertEqual(soundex("B" + letter), "B000")

    def test_output_shape_for_all_letters(self) -> None:
        for letter in string.ascii_letters:
            code = soundex(letter * 7)
            with self.subTest(letter=letter):
                self.assertEqual(len(code), SOUNDEX_LENGTH)
                self.assertEqual(code[0], letter.upper())
                self.assertTrue(code[1:].isdigit())

    def test_deterministic(self) -> None:
        self.assertEqual(
            [soundex("Washington") for _ in range(5)], ["W252"] * 5
        )


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_string(self) -> None:
        for value in (None, 42, b"Robert", ["Robert"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    soundex(value)  # type: ignore[arg-type]

    def test_rejects_empty_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            soundex("")

    def test_rejects_non_alphabetic_characters(self) -> None:
        for value in (" ", "Robert ", "O'Brien", "Smith-Jones", "R2D2", "a.b", "\t"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)

    def test_rejects_non_ascii_letters(self) -> None:
        for value in ("Müller", "Ñandú", "Ζεύς", "é"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)


if __name__ == "__main__":
    unittest.main()

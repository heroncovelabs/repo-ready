import unittest

from repo_ready.soundex_phonetic_encoder_a23p2 import CODE_LENGTH, soundex


class TestSoundex(unittest.TestCase):
    def assert_codes(self, expected: dict[str, str]) -> None:
        for word, code in expected.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), code)

    def test_reference_names(self) -> None:
        self.assert_codes(
            {
                "Robert": "R163",
                "Rupert": "R163",
                "Rubin": "R150",
                "Washington": "W252",
                "Lee": "L000",
                "Gutierrez": "G362",
                "Jackson": "J250",
                "Honeyman": "H555",
                "Tymczak": "T522",
            }
        )

    def test_each_consonant_group(self) -> None:
        groups = {"1": "BFPV", "2": "CGJKQSXZ", "3": "DT", "4": "L", "5": "MN", "6": "R"}
        for digit, letters in groups.items():
            for letter in letters:
                with self.subTest(letter=letter):
                    self.assertEqual(soundex(f"A{letter}"), f"A{digit}00")

    def test_uncoded_letters(self) -> None:
        for letter in "AEIOUYHW":
            with self.subTest(letter=letter):
                self.assertEqual(soundex(f"B{letter}"), "B000")

    def test_adjacent_same_code_is_collapsed(self) -> None:
        self.assert_codes({"Abbott": "A130", "Jackson": "J250", "Adtl": "A340"})

    def test_first_letter_code_is_collapsed(self) -> None:
        self.assert_codes({"Pfister": "P236", "Lloyd": "L300", "BFPV": "B000"})

    def test_h_and_w_do_not_separate_same_code(self) -> None:
        self.assert_codes(
            {
                "Ashcraft": "A261",
                "Ashcroft": "A261",
                "Bwp": "B000",
                "Aswhs": "A200",
                "Schmidt": "S530",
            }
        )

    def test_vowels_and_y_separate_same_code(self) -> None:
        for separator in "AEIOUY":
            with self.subTest(separator=separator):
                self.assertEqual(soundex(f"Ab{separator}b"), "A110")

    def test_pads_and_truncates_to_four_characters(self) -> None:
        self.assert_codes({"A": "A000", "Z": "Z000", "Bcdlmr": "B234"})
        self.assertEqual(len(soundex("Supercalifragilistic")), CODE_LENGTH)

    def test_case_insensitive(self) -> None:
        for word in ("ashcraft", "ASHCRAFT", "aShCrAfT"):
            with self.subTest(word=word):
                self.assertEqual(soundex(word), "A261")

    def test_rejects_invalid_input(self) -> None:
        invalid = (
            "",
            " ",
            " Lee",
            "Lee\n",
            "O'Brien",
            "Smith-Jones",
            "van Dyke",
            "R2D2",
            "Müller",
            "\u0131",
            "\u00df",
            None,
            42,
            b"Robert",
        )
        for word in invalid:
            with self.subTest(word=word):
                with self.assertRaises(ValueError):
                    soundex(word)


if __name__ == "__main__":
    unittest.main()

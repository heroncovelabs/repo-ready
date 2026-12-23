import unittest

from repo_ready.soundex_phonetic_encoder_n23p1 import soundex


class TestSoundexKnownCodes(unittest.TestCase):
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
            "Jackson": "J250",
            "Washington": "W252",
            "Gutierrez": "G362",
            "Lloyd": "L300",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), expected)

    def test_case_insensitive(self) -> None:
        self.assertEqual(soundex("robert"), "R163")
        self.assertEqual(soundex("ROBERT"), "R163")
        self.assertEqual(soundex("rObErT"), "R163")

    def test_deterministic(self) -> None:
        self.assertEqual({soundex("Tymczak") for _ in range(5)}, {"T522"})


class TestSoundexEdgeCases(unittest.TestCase):
    def test_single_letter_is_padded(self) -> None:
        self.assertEqual(soundex("a"), "A000")
        self.assertEqual(soundex("Z"), "Z000")

    def test_short_word_is_padded(self) -> None:
        self.assertEqual(soundex("Lee"), "L000")
        self.assertEqual(soundex("Ab"), "A100")

    def test_long_word_is_truncated(self) -> None:
        self.assertEqual(soundex("Bdlmrbdlmr"), "B345")

    def test_only_vowels_after_first_letter(self) -> None:
        self.assertEqual(soundex("Aeiouy"), "A000")

    def test_first_letter_digit_is_not_repeated(self) -> None:
        self.assertEqual(soundex("Pfister"), "P236")
        self.assertEqual(soundex("Bb"), "B000")

    def test_adjacent_same_digit_collapses(self) -> None:
        self.assertEqual(soundex("Ackk"), "A200")

    def test_h_and_w_do_not_separate_same_digit(self) -> None:
        self.assertEqual(soundex("Ashcraft"), "A261")
        self.assertEqual(soundex("Bwp"), "B000")
        self.assertEqual(soundex("Cshk"), "C000")

    def test_vowels_separate_same_digit(self) -> None:
        self.assertEqual(soundex("Tymczak"), "T522")
        self.assertEqual(soundex("Bab"), "B100")

    def test_first_letter_h_or_w_is_kept(self) -> None:
        self.assertEqual(soundex("Hh"), "H000")
        self.assertEqual(soundex("Whitt"), "W300")


class TestSoundexInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 42, b"Robert", ["R"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    soundex(value)  # type: ignore[arg-type]

    def test_empty_string_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            soundex("")

    def test_non_letters_raise_value_error(self) -> None:
        for value in ("O'Brien", "Smith-Jones", "Ann Lee", "R2D2", " ", "abc\n"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)

    def test_non_ascii_letters_raise_value_error(self) -> None:
        for value in ("Müller", "Ångström", "Straße"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII letters"):
                    soundex(value)


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.soundex_phonetic_encoder_a23p2_d23m2_087 import (
    same_sound,
    soundex,
    soundex_many,
)


class TestSoundex(unittest.TestCase):
    def test_known_codes(self) -> None:
        cases = {
            "Robert": "R163",
            "Rupert": "R163",
            "Rubin": "R150",
            "Ashcraft": "A261",
            "Ashcroft": "A261",
            "Tymczak": "T522",
            "Pfister": "P236",
            "Honeyman": "H555",
            "Lee": "L000",
            "A": "A000",
            "Jackson": "J250",
            "Washington": "W252",
            "Lloyd": "L300",
            "Gutierrez": "G362",
        }
        for word, code in cases.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), code)

    def test_case_insensitive_and_deterministic(self) -> None:
        self.assertEqual(soundex("robert"), soundex("ROBERT"))
        self.assertEqual(soundex("Robert"), soundex("Robert"))

    def test_hw_do_not_separate(self) -> None:
        self.assertEqual(soundex("Bahb"), "B100")
        self.assertEqual(soundex("Sawsa"), "S200")

    def test_vowel_separates(self) -> None:
        self.assertEqual(soundex("Babab"), "B110")

    def test_many_and_same_sound(self) -> None:
        self.assertEqual(soundex_many(["Robert", "Lee"]), ["R163", "L000"])
        self.assertEqual(soundex_many([]), [])
        self.assertTrue(same_sound("Robert", "Rupert"))
        self.assertFalse(same_sound("Robert", "Lee"))

    def test_invalid_values(self) -> None:
        for bad in ["", " ", "a b", "abc1", "O'Brien", "é", "Zoë", "ab\n", "١"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    soundex(bad)
        with self.assertRaises(ValueError):
            soundex_many(["Lee", ""])

    def test_invalid_types(self) -> None:
        for bad in [None, 5, b"abc", ["a"]]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    soundex(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

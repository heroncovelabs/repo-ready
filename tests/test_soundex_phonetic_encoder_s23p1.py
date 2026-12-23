import unittest

from repo_ready.soundex_phonetic_encoder_s23p1 import soundex, soundex_many


class TestSoundexStandardExamples(unittest.TestCase):
    def test_textbook_examples(self) -> None:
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
            "Gutierrez": "G362",
            "Jackson": "J250",
            "Washington": "W252",
            "Lloyd": "L300",
            "Euler": "E460",
            "Gauss": "G200",
            "Hilbert": "H416",
            "Knuth": "K530",
            "Smith": "S530",
            "Smyth": "S530",
        }
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(soundex(word), expected)


class TestSoundexRules(unittest.TestCase):
    def test_single_letter_is_padded(self) -> None:
        self.assertEqual(soundex("a"), "A000")
        self.assertEqual(soundex("B"), "B000")

    def test_two_letters_are_padded(self) -> None:
        self.assertEqual(soundex("Al"), "A400")

    def test_adjacent_duplicate_codes_collapse(self) -> None:
        self.assertEqual(soundex("Bbbbb"), "B000")
        self.assertEqual(soundex("Pfff"), "P000")

    def test_first_letter_code_suppresses_following_duplicate(self) -> None:
        # B and the following P share code 1, so P is dropped.
        self.assertEqual(soundex("Bp"), "B000")
        self.assertEqual(soundex("Pfister"), "P236")

    def test_vowels_separate_equal_codes(self) -> None:
        self.assertEqual(soundex("Bab"), "B100")
        self.assertEqual(soundex("Baab"), "B100")

    def test_h_and_w_do_not_separate_equal_codes(self) -> None:
        self.assertEqual(soundex("Ashcraft"), "A261")
        self.assertEqual(soundex("Bbhb"), "B000")
        self.assertEqual(soundex("Bbab"), "B100")

    def test_y_separates_equal_codes(self) -> None:
        self.assertEqual(soundex("Tymczak"), "T522")
        self.assertEqual(soundex("Bcyc"), "B220")

    def test_truncates_to_four_characters(self) -> None:
        self.assertEqual(soundex("Robertsonian"), "R163")
        self.assertEqual(soundex("Hilbert"), "H416")

    def test_case_insensitive(self) -> None:
        self.assertEqual(soundex("robert"), "R163")
        self.assertEqual(soundex("ROBERT"), "R163")
        self.assertEqual(soundex("rObErT"), "R163")

    def test_output_shape(self) -> None:
        for word in ("x", "Quincy", "Zhang", "Aerts", "Oo"):
            with self.subTest(word=word):
                code = soundex(word)
                self.assertEqual(len(code), 4)
                self.assertTrue(code[0].isalpha() and code[0].isupper())
                self.assertTrue(code[1:].isdigit())

    def test_deterministic(self) -> None:
        self.assertEqual(soundex("Gutierrez"), soundex("Gutierrez"))


class TestSoundexMany(unittest.TestCase):
    def test_returns_codes_in_order(self) -> None:
        self.assertEqual(
            soundex_many(["Robert", "Rupert", "Ashcraft"]),
            ["R163", "R163", "A261"],
        )

    def test_accepts_tuple(self) -> None:
        self.assertEqual(soundex_many(("Lee",)), ["L000"])

    def test_empty_sequence(self) -> None:
        self.assertEqual(soundex_many([]), [])

    def test_invalid_item_raises(self) -> None:
        with self.assertRaises(ValueError):
            soundex_many(["Robert", ""])


class TestSoundexInvalidInput(unittest.TestCase):
    def test_empty_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            soundex("")

    def test_non_letters_raise(self) -> None:
        for bad in ("Robert1", "Ro bert", "a-b", " Lee", "Lee ", "O'Neil", "123"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                soundex(bad)

    def test_non_ascii_letters_raise(self) -> None:
        for bad in ("Zoë", "Ärger", "Ωmega"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                soundex(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 123, b"Robert", ["Robert"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                soundex(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.porter_suffix_trimmer_lite_a23p2 import trim_suffix, trim_suffixes


class TestPorterSuffixTrimmerLite(unittest.TestCase):
    def assert_trims(self, cases: dict[str, str]) -> None:
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(trim_suffix(word), expected)

    def test_step_1a_plurals(self) -> None:
        self.assert_trims(
            {
                "caresses": "caress",
                "ponies": "poni",
                "ties": "ti",
                "caress": "caress",
                "cats": "cat",
            }
        )

    def test_eed_requires_positive_measure(self) -> None:
        self.assert_trims({"agreed": "agree", "feed": "feed"})

    def test_ed_and_ing_require_vowel_in_stem(self) -> None:
        self.assert_trims(
            {
                "plastered": "plaster",
                "bled": "bled",
                "motoring": "motor",
                "sing": "sing",
            }
        )

    def test_cleanup_restores_e(self) -> None:
        self.assert_trims(
            {
                "conflated": "conflate",
                "troubled": "trouble",
                "sized": "size",
                "filing": "file",
            }
        )

    def test_cleanup_double_consonants(self) -> None:
        self.assert_trims(
            {
                "hopping": "hop",
                "tanned": "tan",
                "falling": "fall",
                "hissing": "hiss",
                "fizzed": "fizz",
            }
        )

    def test_cleanup_leaves_other_stems(self) -> None:
        self.assert_trims(
            {
                "failing": "fail",
                "snowing": "snow",
                "boxed": "box",
                "playing": "plai",
            }
        )

    def test_step_1c_terminal_y(self) -> None:
        self.assert_trims({"happy": "happi", "sky": "sky", "cry": "cry"})

    def test_y_is_vowel_only_after_consonant(self) -> None:
        self.assert_trims(
            {
                # "y" after a consonant is a vowel.
                "crying": "cry",
                "dyed": "dy",
                # A leading "y" is a consonant.
                "yed": "yed",
                "ying": "ying",
                # "y" after a vowel is a consonant, so no "e" is appended.
                "toyed": "toi",
                # In "yy" the first is a consonant and the second a vowel.
                "yyed": "yy",
            }
        )

    def test_steps_apply_in_sequence(self) -> None:
        self.assert_trims({"meetings": "meet", "flies": "fli"})

    def test_case_is_normalized(self) -> None:
        self.assert_trims({"Cats": "cat", "HOPPING": "hop", "IS": "is"})

    def test_short_words_are_not_trimmed(self) -> None:
        self.assert_trims({"a": "a", "as": "as", "is": "is", "by": "by"})

    def test_non_alphabetic_strings_are_unchanged(self) -> None:
        for word in ("", "cat's", "Items2", "two words", " cats", "cafés"):
            with self.subTest(word=word):
                self.assertEqual(trim_suffix(word), word)

    def test_long_y_run_does_not_recurse(self) -> None:
        word = "y" * 5000
        self.assertEqual(trim_suffix(word), word[:-1] + "i")

    def test_non_string_raises(self) -> None:
        for value in (None, 3, b"cats"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    trim_suffix(value)

    def test_trim_suffixes_preserves_order_and_duplicates(self) -> None:
        words = (w for w in ["cats", "ponies", "cats"])
        self.assertEqual(trim_suffixes(words), ["cat", "poni", "cat"])
        self.assertEqual(trim_suffixes([]), [])

    def test_trim_suffixes_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            trim_suffixes("cats")


if __name__ == "__main__":
    unittest.main()

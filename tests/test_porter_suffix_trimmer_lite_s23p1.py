import unittest

from repo_ready.porter_suffix_trimmer_lite_s23p1 import trim_suffix, trim_suffixes


class TestPluralRules(unittest.TestCase):
    def test_sses_becomes_ss(self) -> None:
        self.assertEqual(trim_suffix("caresses"), "caress")

    def test_ies_becomes_i_for_words_of_four_or_more_letters(self) -> None:
        self.assertEqual(trim_suffix("ponies"), "poni")
        self.assertEqual(trim_suffix("ties"), "ti")
        self.assertEqual(trim_suffix("dies"), "di")

    def test_ies_kept_for_three_letter_word(self) -> None:
        self.assertEqual(trim_suffix("ies"), "ies")

    def test_final_s_removed_when_longer_than_three_letters(self) -> None:
        self.assertEqual(trim_suffix("cats"), "cat")
        self.assertEqual(trim_suffix("dogs"), "dog")
        self.assertEqual(trim_suffix("sings"), "sing")

    def test_final_s_kept_for_three_letter_word(self) -> None:
        self.assertEqual(trim_suffix("gas"), "gas")
        self.assertEqual(trim_suffix("yes"), "yes")

    def test_ss_us_is_endings_unchanged(self) -> None:
        self.assertEqual(trim_suffix("class"), "class")
        self.assertEqual(trim_suffix("status"), "status")
        self.assertEqual(trim_suffix("analysis"), "analysis")
        self.assertEqual(trim_suffix("is"), "is")


class TestInflectionRules(unittest.TestCase):
    def test_eed_becomes_ee_when_stem_has_vowel(self) -> None:
        self.assertEqual(trim_suffix("agreed"), "agree")

    def test_eed_unchanged_when_stem_has_no_vowel(self) -> None:
        self.assertEqual(trim_suffix("feed"), "feed")

    def test_ed_removed_when_stem_has_vowel(self) -> None:
        self.assertEqual(trim_suffix("walked"), "walk")
        self.assertEqual(trim_suffix("yelled"), "yell")

    def test_ing_removed_when_stem_has_vowel(self) -> None:
        self.assertEqual(trim_suffix("walking"), "walk")

    def test_short_stems_keep_suffix(self) -> None:
        self.assertEqual(trim_suffix("bed"), "bed")
        self.assertEqual(trim_suffix("sing"), "sing")

    def test_stem_without_vowel_keeps_ing(self) -> None:
        self.assertEqual(trim_suffix("string"), "string")

    def test_y_counts_as_vowel_after_first_letter(self) -> None:
        self.assertEqual(trim_suffix("syed"), "sy")
        self.assertEqual(trim_suffix("yed"), "yed")


class TestNormalizationOfInput(unittest.TestCase):
    def test_case_is_folded(self) -> None:
        self.assertEqual(trim_suffix("Cats"), "cat")
        self.assertEqual(trim_suffix("WALKED"), "walk")

    def test_surrounding_whitespace_is_stripped(self) -> None:
        self.assertEqual(trim_suffix("  Dogs \t"), "dog")

    def test_word_without_suffix_is_unchanged(self) -> None:
        self.assertEqual(trim_suffix("cat"), "cat")

    def test_deterministic_across_calls(self) -> None:
        self.assertEqual(trim_suffix("ponies"), trim_suffix("ponies"))


class TestTrimSuffixes(unittest.TestCase):
    def test_maps_words_in_order(self) -> None:
        self.assertEqual(
            trim_suffixes(["cats", "walking", "class", "agreed"]),
            ["cat", "walk", "class", "agree"],
        )

    def test_accepts_generator(self) -> None:
        self.assertEqual(trim_suffixes(w for w in ["dogs"]), ["dog"])

    def test_empty_iterable_gives_empty_list(self) -> None:
        self.assertEqual(trim_suffixes([]), [])
        self.assertEqual(trim_suffixes(iter(())), [])

    def test_bare_string_or_non_iterable_rejected(self) -> None:
        for bad in ("cats", b"cats", bytearray(b"x"), 42, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                trim_suffixes(bad)  # type: ignore[arg-type]

    def test_invalid_element_propagates(self) -> None:
        with self.assertRaises(ValueError):
            trim_suffixes(["cats", "  "])


class TestErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for bad in (5, None, b"cats", ["cats"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                trim_suffix(bad)  # type: ignore[arg-type]

    def test_blank_rejected(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trim_suffix(bad)

    def test_non_letters_rejected(self) -> None:
        for bad in ("cat1", "a-b", "don't", "a b", "café", "cats."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trim_suffix(bad)


if __name__ == "__main__":
    unittest.main()

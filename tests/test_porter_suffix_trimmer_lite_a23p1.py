import unittest

from repo_ready.porter_suffix_trimmer_lite_a23p1 import (
    _measure,
    _vowel_flags,
    stem_word,
    stem_words,
)


class TestPluralRules(unittest.TestCase):
    def test_sses_becomes_ss(self) -> None:
        self.assertEqual(stem_word("caresses"), "caress")

    def test_ies_becomes_i(self) -> None:
        self.assertEqual(stem_word("ponies"), "poni")
        self.assertEqual(stem_word("ties"), "ti")

    def test_ss_is_kept(self) -> None:
        self.assertEqual(stem_word("caress"), "caress")
        self.assertEqual(stem_word("class"), "class")

    def test_plain_s_removed(self) -> None:
        self.assertEqual(stem_word("cats"), "cat")
        self.assertEqual(stem_word("s"), "")

    def test_word_without_suffix_unchanged(self) -> None:
        self.assertEqual(stem_word("cat"), "cat")


class TestPastAndProgressiveRules(unittest.TestCase):
    def test_eed_with_measure_becomes_ee(self) -> None:
        self.assertEqual(stem_word("agreed"), "agree")

    def test_eed_with_zero_measure_kept(self) -> None:
        self.assertEqual(stem_word("feed"), "feed")
        self.assertEqual(stem_word("feeds"), "feed")

    def test_ed_removed_when_stem_has_vowel(self) -> None:
        self.assertEqual(stem_word("plastered"), "plaster")
        self.assertEqual(stem_word("motored"), "motor")

    def test_ed_kept_when_stem_has_no_vowel(self) -> None:
        self.assertEqual(stem_word("bled"), "bled")

    def test_ing_removed_when_stem_has_vowel(self) -> None:
        self.assertEqual(stem_word("sing"), "sing")
        self.assertEqual(stem_word("walking"), "walk")

    def test_ing_kept_when_stem_has_no_vowel(self) -> None:
        self.assertEqual(stem_word("ing"), "ing")

    def test_at_bl_iz_regain_e(self) -> None:
        self.assertEqual(stem_word("conflated"), "conflate")
        self.assertEqual(stem_word("troubled"), "trouble")
        self.assertEqual(stem_word("sized"), "size")

    def test_double_consonant_reduced(self) -> None:
        self.assertEqual(stem_word("hopping"), "hop")
        self.assertEqual(stem_word("fizzed"), "fizz")

    def test_double_l_s_z_kept(self) -> None:
        self.assertEqual(stem_word("falling"), "fall")
        self.assertEqual(stem_word("hissing"), "hiss")

    def test_short_cvc_stem_regains_e(self) -> None:
        self.assertEqual(stem_word("filing"), "file")
        self.assertEqual(stem_word("hoping"), "hope")

    def test_cvc_with_final_w_x_y_not_regained(self) -> None:
        self.assertEqual(stem_word("sowing"), "sow")
        self.assertEqual(stem_word("playing"), "play")

    def test_measure_two_cvc_not_regained(self) -> None:
        self.assertEqual(stem_word("hopefully"), "hopefully")
        self.assertEqual(stem_word("bringing"), "bring")


class TestNormalizationBehaviour(unittest.TestCase):
    def test_lower_cases_input(self) -> None:
        self.assertEqual(stem_word("Ponies"), "poni")
        self.assertEqual(stem_word("CATS"), "cat")

    def test_deterministic_repeat(self) -> None:
        self.assertEqual(stem_word("hopping"), stem_word("hopping"))

    def test_helper_vowel_flags_treat_y_after_consonant_as_vowel(self) -> None:
        self.assertEqual(_vowel_flags("sky"), [False, False, True])
        self.assertEqual(_vowel_flags("yes"), [False, True, False])

    def test_helper_measure(self) -> None:
        self.assertEqual(_measure(""), 0)
        self.assertEqual(_measure("tr"), 0)
        self.assertEqual(_measure("tree"), 0)
        self.assertEqual(_measure("trouble"), 1)
        self.assertEqual(_measure("oaten"), 2)


class TestStemWords(unittest.TestCase):
    def test_maps_in_input_order(self) -> None:
        self.assertEqual(
            stem_words(["cats", "ponies", "hopping"]), ["cat", "poni", "hop"]
        )

    def test_empty_iterable(self) -> None:
        self.assertEqual(stem_words([]), [])

    def test_accepts_generator(self) -> None:
        self.assertEqual(stem_words(w for w in ("cats",)), ["cat"])

    def test_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            stem_words("cats")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            stem_words(42)  # type: ignore[arg-type]

    def test_invalid_item_propagates(self) -> None:
        with self.assertRaises(ValueError):
            stem_words(["cats", ""])


class TestErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for bad in (None, 3, b"cats", ["cats"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                stem_word(bad)  # type: ignore[arg-type]

    def test_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stem_word("")

    def test_non_letters_rejected(self) -> None:
        for bad in ("cat s", "cats1", "caf\u00e9", "it's", "-cat"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stem_word(bad)


if __name__ == "__main__":
    unittest.main()

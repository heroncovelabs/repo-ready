import unittest

from repo_ready.porter_suffix_trimmer_lite_m23p1 import trim_suffix, trim_suffixes


class RuleTestCase(unittest.TestCase):
    def assert_trims(self, cases: dict[str, str]) -> None:
        for word, expected in cases.items():
            with self.subTest(word=word):
                self.assertEqual(trim_suffix(word), expected)


class TestPlurals(RuleTestCase):
    def test_plural_rules(self) -> None:
        self.assert_trims(
            {
                "caresses": "caress",
                "ponies": "poni",
                "ties": "ti",
                "caress": "caress",
                "cats": "cat",
                "its": "it",
            }
        )


class TestInflections(RuleTestCase):
    def test_eed(self) -> None:
        self.assert_trims({"agreed": "agree", "feed": "feed", "eed": "eed"})

    def test_ed_and_ing_need_a_vowel_in_the_stem(self) -> None:
        self.assert_trims(
            {
                "plastered": "plaster",
                "motoring": "motor",
                "bled": "bled",
                "sing": "sing",
                "ing": "ing",
            }
        )

    def test_restores_e(self) -> None:
        self.assert_trims(
            {
                "conflated": "conflate",
                "troubled": "trouble",
                "sized": "size",
                "organized": "organize",
                "filing": "file",
                "hoping": "hope",
            }
        )

    def test_double_consonants(self) -> None:
        self.assert_trims(
            {
                "hopping": "hop",
                "tanned": "tan",
                "added": "ad",
                "falling": "fall",
                "hissing": "hiss",
                "fizzed": "fizz",
            }
        )

    def test_stems_left_without_e(self) -> None:
        self.assert_trims(
            {"failing": "fail", "boxed": "box", "snowing": "snow", "playing": "plai"}
        )


class TestFinalY(RuleTestCase):
    def test_final_y(self) -> None:
        self.assert_trims(
            {"happy": "happi", "sky": "sky", "toy": "toi", "crying": "cry"}
        )

    def test_steps_run_in_order(self) -> None:
        self.assert_trims({"days": "dai", "meetings": "meet"})


class TestEdgeCases(RuleTestCase):
    def test_short_words_are_unchanged(self) -> None:
        self.assert_trims({"a": "a", "s": "s", "as": "as", "is": "is", "by": "by"})

    def test_bare_suffixes(self) -> None:
        self.assert_trims({"sses": "ss", "ies": "i"})

    def test_case_is_preserved(self) -> None:
        self.assert_trims(
            {
                "Ponies": "Poni",
                "CATS": "CAT",
                "HOPING": "HOPE",
                "HAPPY": "HAPPI",
                "Running": "Run",
            }
        )


class TestBatch(unittest.TestCase):
    def test_preserves_order_and_duplicates(self) -> None:
        self.assertEqual(
            trim_suffixes(["cats", "hopping", "cats"]), ["cat", "hop", "cat"]
        )

    def test_accepts_generators_and_empty_input(self) -> None:
        self.assertEqual(trim_suffixes(word for word in ("ties",)), ["ti"])
        self.assertEqual(trim_suffixes([]), [])


class TestErrors(unittest.TestCase):
    def test_non_string_word(self) -> None:
        for value in (None, 1, b"cats", ["cats"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                trim_suffix(value)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        for value in ("", " ", " cats", "cats\n", "two words", "cat's", "a1", "cafés"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                trim_suffix(value)

    def test_invalid_batch_container(self) -> None:
        for value in ("cats", b"cats", bytearray(b"cats"), None, 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                trim_suffixes(value)  # type: ignore[arg-type]

    def test_invalid_batch_item(self) -> None:
        with self.assertRaises(TypeError):
            trim_suffixes(["cats", 2])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            trim_suffixes(["cats", ""])


if __name__ == "__main__":
    unittest.main()

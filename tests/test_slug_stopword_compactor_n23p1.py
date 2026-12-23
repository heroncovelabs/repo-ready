import unittest

from repo_ready.slug_stopword_compactor_n23p1 import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STOPWORDS,
    compact_slug,
)


class TestNormalization(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self) -> None:
        self.assertEqual(compact_slug("Hello, World! (v2.0)"), "hello-world-v2-0")

    def test_collapses_and_trims_separators(self) -> None:
        self.assertEqual(compact_slug("  --Foo___bar // baz--  "), "foo-bar-baz")

    def test_apostrophes_do_not_split_words(self) -> None:
        self.assertEqual(compact_slug("Don't stop the team\u2019s work"), "dont-stop-the-teams-work")

    def test_folds_accents_and_compatibility_characters(self) -> None:
        self.assertEqual(compact_slug("Caf\u00e9 Stra\u00dfe \uff21\uff22\uff23"), "cafe-strasse-abc")
        self.assertEqual(compact_slug("Cafe\u0301"), "cafe")
        self.assertEqual(compact_slug("Acme\u2122"), "acmetm")

    def test_unmappable_characters_separate_words(self) -> None:
        self.assertEqual(compact_slug("red\u65e5\u672cblue \U0001f680 go"), "red-blue-go")

    def test_returns_empty_string_without_words(self) -> None:
        for text in ("", "   ", "!?--...", "\u65e5\u672c"):
            with self.subTest(text=text):
                self.assertEqual(compact_slug(text), "")


class TestStopwords(unittest.TestCase):
    def test_keeps_all_words_by_default(self) -> None:
        self.assertEqual(compact_slug("The Art of the Deal"), "the-art-of-the-deal")

    def test_removes_default_stopwords_when_requested(self) -> None:
        self.assertEqual(
            compact_slug("The Art of the Deal", stopwords=DEFAULT_STOPWORDS), "art-deal"
        )

    def test_matches_whole_words_only(self) -> None:
        self.assertEqual(compact_slug("Theory of another", stopwords=["the", "of", "an"]), "theory-another")

    def test_normalizes_custom_stopwords(self) -> None:
        self.assertEqual(
            compact_slug("Don't visit the CAF\u00c9 today", stopwords=["DON\u2019T", "caf\u00e9"]),
            "visit-the-today",
        )

    def test_accepts_one_shot_iterables(self) -> None:
        self.assertEqual(compact_slug("a b a c", stopwords=iter(["a"])), "b-c")

    def test_all_stopwords_yields_empty_string(self) -> None:
        self.assertEqual(compact_slug("Of the, and!", stopwords=DEFAULT_STOPWORDS), "")


class TestLengthBound(unittest.TestCase):
    def test_keeps_whole_words(self) -> None:
        cases = {13: "alpha-beta", 16: "alpha-beta-gamma", 11: "alpha-beta", 10: "alpha-beta", 9: "alpha"}
        for max_length, expected in cases.items():
            with self.subTest(max_length=max_length):
                self.assertEqual(compact_slug("alpha beta gamma", max_length), expected)

    def test_does_not_skip_ahead_to_shorter_words(self) -> None:
        self.assertEqual(compact_slug("one seventeen a", 6), "one")

    def test_cuts_oversized_first_word(self) -> None:
        self.assertEqual(compact_slug("extraordinary day", 5), "extra")

    def test_stopwords_are_removed_before_length_bound(self) -> None:
        self.assertEqual(
            compact_slug("the end of the road", 8, DEFAULT_STOPWORDS), "end-road"
        )

    def test_bound_and_hyphen_invariants(self) -> None:
        text = "A quick, brown fox -- jumps over the lazy dog!"
        for max_length in range(1, 50):
            with self.subTest(max_length=max_length):
                slug = compact_slug(text, max_length)
                self.assertRegex(slug, r"\A[a-z0-9]+(-[a-z0-9]+)*\Z")
                self.assertLessEqual(len(slug), max_length)

    def test_default_bound(self) -> None:
        self.assertEqual(compact_slug("x" * 200), "x" * DEFAULT_MAX_LENGTH)


class TestValidation(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        for text in (None, b"abc", 3):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    compact_slug(text)

    def test_rejects_invalid_max_length(self) -> None:
        for max_length in (0, -1, 2.5, "10", True, None):
            with self.subTest(max_length=max_length):
                with self.assertRaises(ValueError):
                    compact_slug("abc", max_length)

    def test_rejects_invalid_stopwords(self) -> None:
        for stopwords in ("the", [None], [""], ["!!"], ["of the"]):
            with self.subTest(stopwords=stopwords):
                with self.assertRaises(ValueError):
                    compact_slug("abc", stopwords=stopwords)


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.slug_stopword_compactor_s23p1 import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STOPWORDS,
    compact_slug,
)


class TestHappyPaths(unittest.TestCase):
    def test_lowercases_and_joins_words_with_hyphens(self) -> None:
        self.assertEqual(compact_slug("Hello World"), "hello-world")

    def test_strips_punctuation(self) -> None:
        self.assertEqual(compact_slug("Hello, World! (2026) #1?"), "hello-world-2026-1")

    def test_collapses_runs_of_separators(self) -> None:
        self.assertEqual(compact_slug("a   --  b\t\n c"), "a-b-c")

    def test_keeps_digits(self) -> None:
        self.assertEqual(compact_slug("Release 0.4.0"), "release-0-4-0")

    def test_folds_accents_to_ascii(self) -> None:
        self.assertEqual(compact_slug("Café Crème"), "cafe-creme")

    def test_drops_non_ascii_without_error(self) -> None:
        self.assertEqual(compact_slug("Ormas ✓ 日本 ready"), "ormas-ready")

    def test_default_keeps_stopwords(self) -> None:
        self.assertEqual(compact_slug("The end of the road"), "the-end-of-the-road")

    def test_removes_stopwords_when_given(self) -> None:
        self.assertEqual(
            compact_slug("The end of the road", stopwords=DEFAULT_STOPWORDS),
            "end-road",
        )

    def test_custom_stopwords(self) -> None:
        self.assertEqual(
            compact_slug("Build the fast engine", stopwords=["fast", "The"]),
            "build-engine",
        )

    def test_stopword_matching_is_case_insensitive(self) -> None:
        self.assertEqual(compact_slug("THE Cat", stopwords=["the"]), "cat")

    def test_stopword_with_punctuation_matches_its_words(self) -> None:
        self.assertEqual(compact_slug("state-of-the-art", stopwords=["of-the"]), "state-art")

    def test_stopword_only_text_yields_empty_string(self) -> None:
        self.assertEqual(compact_slug("the and of", stopwords=DEFAULT_STOPWORDS), "")

    def test_empty_stopword_iterable_removes_nothing(self) -> None:
        self.assertEqual(compact_slug("the cat", stopwords=[]), "the-cat")

    def test_is_deterministic(self) -> None:
        text = "Deterministic output: same input, same slug!"
        self.assertEqual(compact_slug(text), compact_slug(text))

    def test_default_max_length_is_applied(self) -> None:
        text = " ".join(["word"] * 40)
        slug = compact_slug(text)
        self.assertLessEqual(len(slug), DEFAULT_MAX_LENGTH)
        self.assertEqual(slug, "-".join(["word"] * 12))


class TestEdgeCases(unittest.TestCase):
    def test_empty_text_yields_empty_slug(self) -> None:
        self.assertEqual(compact_slug(""), "")

    def test_punctuation_only_yields_empty_slug(self) -> None:
        self.assertEqual(compact_slug("!!! ??? ..."), "")

    def test_no_leading_or_trailing_hyphens(self) -> None:
        for text in ("  --Hi--  ", "-start", "end-", "...x..."):
            with self.subTest(text=text):
                slug = compact_slug(text)
                self.assertFalse(slug.startswith("-"))
                self.assertFalse(slug.endswith("-"))

    def test_only_lowercase_ascii_letters_digits_and_hyphens(self) -> None:
        slug = compact_slug("Ünïcødé ＡＢＣ 123 !@#$ Ωmega_test")
        self.assertRegex(slug, r"^[a-z0-9]+(-[a-z0-9]+)*$")

    def test_fullwidth_letters_are_folded(self) -> None:
        self.assertEqual(compact_slug("ＡＢＣ"), "abc")

    def test_underscores_become_separators(self) -> None:
        self.assertEqual(compact_slug("snake_case_name"), "snake-case-name")

    def test_max_length_one(self) -> None:
        self.assertEqual(compact_slug("hello world", max_length=1), "h")

    def test_max_length_exact_fit_keeps_all_words(self) -> None:
        self.assertEqual(compact_slug("ab cd", max_length=5), "ab-cd")

    def test_max_length_one_short_of_fit_drops_last_word(self) -> None:
        self.assertEqual(compact_slug("ab cd", max_length=4), "ab")

    def test_oversized_single_word_is_cut(self) -> None:
        self.assertEqual(compact_slug("abcdefghij", max_length=4), "abcd")

    def test_oversized_first_word_is_cut_and_rest_dropped(self) -> None:
        self.assertEqual(compact_slug("abcdefghij klm", max_length=4), "abcd")

    def test_truncation_never_leaves_trailing_hyphen(self) -> None:
        for limit in range(1, 25):
            with self.subTest(max_length=limit):
                slug = compact_slug("alpha beta gamma delta epsilon", max_length=limit)
                self.assertLessEqual(len(slug), limit)
                self.assertFalse(slug.endswith("-"))
                self.assertFalse(slug.startswith("-"))

    def test_truncation_keeps_whole_words(self) -> None:
        self.assertEqual(
            compact_slug("alpha beta gamma delta", max_length=11), "alpha-beta"
        )

    def test_large_max_length_does_not_pad(self) -> None:
        self.assertEqual(compact_slug("short", max_length=1000), "short")

    def test_stopwords_removed_before_length_budget(self) -> None:
        self.assertEqual(
            compact_slug("the big red fox", max_length=7, stopwords=["the"]),
            "big-red",
        )

    def test_repeated_words_are_kept(self) -> None:
        self.assertEqual(compact_slug("go go go"), "go-go-go")

    def test_stopwords_iterable_may_be_generator(self) -> None:
        self.assertEqual(
            compact_slug("a b c", stopwords=(word for word in ["b"])),
            "a-c",
        )

    def test_stopword_entry_with_surrounding_space_is_normalized(self) -> None:
        self.assertEqual(compact_slug("Hello World", stopwords=[" WORLD "]), "hello")


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        for text in (None, 42, b"bytes", ["a"]):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    compact_slug(text)

    def test_rejects_invalid_max_length(self) -> None:
        for max_length in (0, -1, 1.5, "10", None, True, False):
            with self.subTest(max_length=max_length):
                with self.assertRaises(ValueError):
                    compact_slug("hello", max_length=max_length)

    def test_rejects_string_as_stopwords(self) -> None:
        with self.assertRaises(ValueError):
            compact_slug("the cat", stopwords="the")

    def test_rejects_non_string_stopword_entries(self) -> None:
        for entries in (["the", 1], [None], [b"the"]):
            with self.subTest(stopwords=entries):
                with self.assertRaises(ValueError):
                    compact_slug("the cat", stopwords=entries)


if __name__ == "__main__":
    unittest.main()

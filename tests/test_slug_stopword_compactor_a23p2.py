import unittest

from repo_ready.slug_stopword_compactor_a23p2 import DEFAULT_MAX_LENGTH, compact_slug


class TestCompactSlug(unittest.TestCase):
    def test_lowercases_and_joins_words(self) -> None:
        self.assertEqual(compact_slug("Hello World 42"), "hello-world-42")

    def test_punctuation_and_repeated_separators(self) -> None:
        self.assertEqual(compact_slug("  --Hello, _ World!!-- "), "hello-world")
        self.assertEqual(compact_slug("a/b.c&d"), "a-b-c-d")

    def test_apostrophes_do_not_split_words(self) -> None:
        self.assertEqual(compact_slug("Don't stop, it\u2019s fine"), "dont-stop-its-fine")

    def test_non_ascii_text(self) -> None:
        self.assertEqual(compact_slug("Café Déjà Vu"), "cafe-deja-vu")
        self.assertEqual(compact_slug("Straße \u0130"), "strasse-i")
        self.assertEqual(compact_slug("abc\u4e2ddef\u2014ghi"), "abc-def-ghi")

    def test_empty_results(self) -> None:
        for text in ("", "   ", "!!!---", "\u4e2d\u6587"):
            with self.subTest(text=text):
                self.assertEqual(compact_slug(text), "")

    def test_stopwords_not_removed_by_default(self) -> None:
        self.assertEqual(compact_slug("The Art of War"), "the-art-of-war")

    def test_removes_whole_word_stopwords(self) -> None:
        self.assertEqual(
            compact_slug("The Art of Theory", stopwords=["THE", "of"]), "art-theory"
        )

    def test_stopwords_are_normalised(self) -> None:
        self.assertEqual(
            compact_slug("Don't open the café", stopwords=["don't", "Café"]),
            "open-the",
        )

    def test_accepts_one_shot_iterable_of_stopwords(self) -> None:
        stopwords = (word for word in ["a"])
        self.assertEqual(compact_slug("a b a c", stopwords=stopwords), "b-c")

    def test_all_words_are_stopwords(self) -> None:
        self.assertEqual(compact_slug("of the", stopwords={"of", "the"}), "")

    def test_truncates_at_word_boundary(self) -> None:
        self.assertEqual(compact_slug("alpha beta gamma", max_length=10), "alpha-beta")
        self.assertEqual(compact_slug("alpha beta gamma", max_length=9), "alpha")
        self.assertEqual(compact_slug("alpha beta", max_length=6), "alpha")

    def test_does_not_skip_a_long_word_to_fit_a_later_one(self) -> None:
        self.assertEqual(compact_slug("ab cdefgh i", max_length=5), "ab")

    def test_cuts_an_overlong_first_word(self) -> None:
        self.assertEqual(compact_slug("abcdefgh ij", max_length=4), "abcd")
        self.assertEqual(compact_slug("abc def", max_length=1), "a")

    def test_stopwords_removed_before_truncation(self) -> None:
        self.assertEqual(
            compact_slug("the quick fox", max_length=9, stopwords=["the"]),
            "quick-fox",
        )

    def test_default_max_length(self) -> None:
        self.assertEqual(DEFAULT_MAX_LENGTH, 80)
        self.assertEqual(compact_slug("x" * 100), "x" * 80)

    def test_rejects_non_string_text(self) -> None:
        for text in (None, 3, b"abc"):
            with self.subTest(text=text), self.assertRaises(TypeError):
                compact_slug(text)  # type: ignore[arg-type]

    def test_rejects_non_integer_max_length(self) -> None:
        for max_length in (None, 2.5, "10", True):
            with self.subTest(max_length=max_length), self.assertRaises(TypeError):
                compact_slug("abc", max_length=max_length)  # type: ignore[arg-type]

    def test_rejects_non_positive_max_length(self) -> None:
        for max_length in (0, -1):
            with self.subTest(max_length=max_length), self.assertRaises(ValueError):
                compact_slug("abc", max_length=max_length)

    def test_rejects_invalid_stopword_containers_and_items(self) -> None:
        for stopwords in ("the", b"the", 5, [None], ["a", 1]):
            with self.subTest(stopwords=stopwords), self.assertRaises(TypeError):
                compact_slug("abc", stopwords=stopwords)  # type: ignore[arg-type]

    def test_rejects_stopwords_that_are_not_one_word(self) -> None:
        for stopword in ("", "!!", "of the", "e-mail"):
            with self.subTest(stopword=stopword), self.assertRaises(ValueError):
                compact_slug("abc", stopwords=[stopword])


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.slug_stopword_compactor_a23p1 import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STOPWORDS,
    slugify,
)


class TestSlugifyHappyPaths(unittest.TestCase):
    def test_basic_title(self) -> None:
        self.assertEqual(slugify("Hello World"), "hello-world")

    def test_punctuation_is_stripped(self) -> None:
        self.assertEqual(slugify("Hello, World! (2024 edition)"), "hello-world-2024-edition")

    def test_runs_of_separators_collapse(self) -> None:
        self.assertEqual(slugify("  foo -- bar__baz\t\nqux  "), "foo-bar-baz-qux")

    def test_apostrophes_are_removed_not_split(self) -> None:
        self.assertEqual(slugify("Don't stop"), "dont-stop")
        self.assertEqual(slugify("It’s here"), "its-here")

    def test_accents_fold_to_ascii(self) -> None:
        self.assertEqual(slugify("Café Crème Brûlée"), "cafe-creme-brulee")

    def test_non_ascii_without_equivalent_is_dropped(self) -> None:
        self.assertEqual(slugify("日本 guide ☃"), "guide")

    def test_output_is_lowercase_ascii(self) -> None:
        slug = slugify("MiXeD ÇASE Ünïcode 123")
        self.assertEqual(slug, "mixed-case-unicode-123")
        self.assertTrue(slug.isascii())
        self.assertEqual(slug, slug.lower())

    def test_default_stopwords_removed(self) -> None:
        self.assertEqual(
            slugify("The Quick Brown Fox and the Lazy Dog", stopwords=DEFAULT_STOPWORDS),
            "quick-brown-fox-lazy-dog",
        )

    def test_stopwords_kept_by_default(self) -> None:
        self.assertEqual(slugify("The Art of War"), "the-art-of-war")

    def test_custom_stopwords_case_insensitive(self) -> None:
        self.assertEqual(slugify("Foo bar BAZ qux", stopwords=["BAR", "baz"]), "foo-qux")

    def test_custom_stopwords_are_ascii_folded(self) -> None:
        self.assertEqual(slugify("Le café noir", stopwords=["CAFÉ", "le"]), "noir")

    def test_stopwords_accept_any_iterable(self) -> None:
        self.assertEqual(slugify("a b c", stopwords=(w for w in ["b"])), "a-c")
        self.assertEqual(slugify("a b c", stopwords=set()), "a-b-c")

    def test_deterministic(self) -> None:
        text = "Some Repeated Title, with Punctuation!"
        results = {slugify(text, max_length=20, stopwords=DEFAULT_STOPWORDS) for _ in range(5)}
        self.assertEqual(results, {"some-repeated-title"})


class TestSlugifyLength(unittest.TestCase):
    def test_default_max_length(self) -> None:
        slug = slugify("word " * 100)
        self.assertLessEqual(len(slug), DEFAULT_MAX_LENGTH)
        self.assertFalse(slug.endswith("-"))

    def test_truncates_at_word_boundary(self) -> None:
        self.assertEqual(slugify("alpha beta gamma delta", max_length=16), "alpha-beta-gamma")
        self.assertEqual(slugify("alpha beta gamma delta", max_length=15), "alpha-beta")

    def test_exact_fit(self) -> None:
        self.assertEqual(slugify("alpha beta", max_length=10), "alpha-beta")

    def test_long_first_word_hard_truncated(self) -> None:
        self.assertEqual(slugify("supercalifragilistic word", max_length=5), "super")

    def test_max_length_one(self) -> None:
        self.assertEqual(slugify("abc def", max_length=1), "a")

    def test_never_trailing_or_leading_hyphen(self) -> None:
        text = "-- Leading and trailing punctuation! ... ok --"
        for limit in range(1, 50):
            with self.subTest(limit=limit):
                slug = slugify(text, max_length=limit, stopwords=DEFAULT_STOPWORDS)
                self.assertLessEqual(len(slug), limit)
                self.assertFalse(slug.startswith("-"))
                self.assertFalse(slug.endswith("-"))
                self.assertNotIn("--", slug)

    def test_truncation_applies_after_stopword_removal(self) -> None:
        self.assertEqual(
            slugify("the a an alpha beta", max_length=10, stopwords=DEFAULT_STOPWORDS),
            "alpha-beta",
        )


class TestSlugifyEdgeCases(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(slugify(""), "")

    def test_only_punctuation(self) -> None:
        self.assertEqual(slugify("!!! --- ???"), "")

    def test_only_unconvertible_characters(self) -> None:
        self.assertEqual(slugify("日本語", stopwords=DEFAULT_STOPWORDS), "")

    def test_all_stopwords_falls_back_to_unfiltered(self) -> None:
        self.assertEqual(slugify("To Be or Not", stopwords=["to", "be", "or", "not"]), "to-be-or-not")

    def test_all_stopwords_fallback_still_bounded(self) -> None:
        self.assertEqual(slugify("The And Of", max_length=7, stopwords=DEFAULT_STOPWORDS), "the-and")

    def test_digits_preserved(self) -> None:
        self.assertEqual(slugify("Version 2.0.1"), "version-2-0-1")

    def test_default_stopwords_is_frozen(self) -> None:
        self.assertIsInstance(DEFAULT_STOPWORDS, frozenset)
        self.assertIn("the", DEFAULT_STOPWORDS)


class TestSlugifyErrors(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for bad in (None, 123, b"bytes", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    slugify(bad)  # type: ignore[arg-type]

    def test_max_length_must_be_int(self) -> None:
        for bad in (1.5, "10", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    slugify("abc", max_length=bad)  # type: ignore[arg-type]

    def test_max_length_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "max_length"):
                    slugify("abc", max_length=bad)

    def test_stopwords_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            slugify("abc", stopwords="the")
        with self.assertRaises(TypeError):
            slugify("abc", stopwords=b"the")  # type: ignore[arg-type]

    def test_stopwords_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            slugify("abc", stopwords=42)  # type: ignore[arg-type]

    def test_stopwords_non_str_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            slugify("abc", stopwords=["ok", 3])  # type: ignore[list-item]

    def test_stopwords_must_be_single_word(self) -> None:
        for bad in ("", "  ", "!!", "two words", "a-b"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "stopword"):
                    slugify("abc", stopwords=[bad])


if __name__ == "__main__":
    unittest.main()

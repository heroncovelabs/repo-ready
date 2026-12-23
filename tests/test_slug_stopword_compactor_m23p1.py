import unittest

from repo_ready.slug_stopword_compactor_m23p1 import DEFAULT_STOPWORDS, slugify


class TestSlugify(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(slugify("Hello, World!"), "hello-world")

    def test_punctuation_and_spaces_collapse(self) -> None:
        self.assertEqual(slugify("  --a!!b__c  "), "a-b-c")

    def test_accents_folded(self) -> None:
        self.assertEqual(slugify("Café Déjà Vu"), "cafe-deja-vu")

    def test_non_ascii_dropped(self) -> None:
        self.assertEqual(slugify("abc 日本 def"), "abc-def")

    def test_stopwords(self) -> None:
        self.assertEqual(
            slugify("The Art of the Deal", stopwords=DEFAULT_STOPWORDS), "art-deal"
        )

    def test_stopwords_case_insensitive(self) -> None:
        self.assertEqual(slugify("Foo BAR", stopwords=["bar"]), "foo")

    def test_no_stopwords_by_default(self) -> None:
        self.assertEqual(slugify("the end"), "the-end")

    def test_truncation_no_trailing_hyphen(self) -> None:
        self.assertEqual(slugify("abcd efgh", max_length=5), "abcd")
        self.assertEqual(slugify("abcd efgh", max_length=6), "abcd-e")

    def test_exact_length(self) -> None:
        self.assertEqual(len(slugify("a" * 100, max_length=10)), 10)

    def test_deterministic(self) -> None:
        self.assertEqual(slugify("X y Z"), slugify("X y Z"))

    def test_digits(self) -> None:
        self.assertEqual(slugify("Top 10 Tips"), "top-10-tips")

    def test_empty_slug_raises(self) -> None:
        for text in ("", "!!!", "日本"):
            with self.assertRaises(ValueError):
                slugify(text)

    def test_all_stopwords_raises(self) -> None:
        with self.assertRaises(ValueError):
            slugify("the of", stopwords=DEFAULT_STOPWORDS)

    def test_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            slugify(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            slugify("a", max_length="5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            slugify("a", max_length=True)
        with self.assertRaises(TypeError):
            slugify("a", stopwords="the")
        with self.assertRaises(TypeError):
            slugify("a", stopwords=[1])  # type: ignore[list-item]

    def test_bad_max_length(self) -> None:
        for n in (0, -1):
            with self.assertRaises(ValueError):
                slugify("a", max_length=n)


if __name__ == "__main__":
    unittest.main()

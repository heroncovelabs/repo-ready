import unittest

from repo_ready.ngram_jaccard_similarity_c23p1 import (
    char_jaccard,
    char_ngrams,
    jaccard,
    normalize_text,
    sorted_ngrams,
    token_jaccard,
    token_ngrams,
    tokenize,
)


class TestNormalizeText(unittest.TestCase):
    def test_casefolds_and_collapses_whitespace(self) -> None:
        self.assertEqual(normalize_text("  Hello \t\n  WORLD  "), "hello world")

    def test_nfkc_and_casefold(self) -> None:
        self.assertEqual(normalize_text("ＡＢＣ"), "abc")
        self.assertEqual(normalize_text("Straße"), normalize_text("STRASSE"))

    def test_empty_and_whitespace_only(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(" \t\n "), "")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_text(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_text(b"bytes")  # type: ignore[arg-type]


class TestTokenize(unittest.TestCase):
    def test_strips_punctuation(self) -> None:
        self.assertEqual(tokenize("Hello, world! It's 2026."), ["hello", "world", "it", "s", "2026"])

    def test_empty(self) -> None:
        self.assertEqual(tokenize("  ...  "), [])


class TestCharNgrams(unittest.TestCase):
    def test_trigrams(self) -> None:
        self.assertEqual(char_ngrams("Abcd"), frozenset({"abc", "bcd"}))

    def test_bigrams_include_space_and_dedupe(self) -> None:
        self.assertEqual(char_ngrams("aa  aa", 2), frozenset({"aa", "a ", " a"}))

    def test_unigrams(self) -> None:
        self.assertEqual(char_ngrams("abca", 1), frozenset({"a", "b", "c"}))

    def test_short_text_is_single_gram(self) -> None:
        self.assertEqual(char_ngrams("Ab", 3), frozenset({"ab"}))

    def test_exact_length(self) -> None:
        self.assertEqual(char_ngrams("abc", 3), frozenset({"abc"}))

    def test_empty(self) -> None:
        self.assertEqual(char_ngrams("   "), frozenset())

    def test_invalid_n(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                char_ngrams("abc", bad)
        for bad in (True, 2.0, "3", None):
            with self.assertRaises(TypeError):
                char_ngrams("abc", bad)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        with self.assertRaises(TypeError):
            char_ngrams(123)  # type: ignore[arg-type]


class TestTokenNgrams(unittest.TestCase):
    def test_unigrams_default(self) -> None:
        self.assertEqual(
            token_ngrams("the cat the dog"),
            frozenset({("the",), ("cat",), ("dog",)}),
        )

    def test_bigrams(self) -> None:
        self.assertEqual(
            token_ngrams("The cat, the CAT!", 2),
            frozenset({("the", "cat"), ("cat", "the")}),
        )

    def test_short_token_list_is_single_gram(self) -> None:
        self.assertEqual(token_ngrams("one two", 3), frozenset({("one", "two")}))

    def test_empty(self) -> None:
        self.assertEqual(token_ngrams("!!!", 2), frozenset())

    def test_invalid_n(self) -> None:
        with self.assertRaises(ValueError):
            token_ngrams("a b", 0)
        with self.assertRaises(TypeError):
            token_ngrams("a b", False)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        with self.assertRaises(TypeError):
            token_ngrams(["a", "b"])  # type: ignore[arg-type]


class TestSortedNgrams(unittest.TestCase):
    def test_sorts_strings_and_tuples(self) -> None:
        self.assertEqual(sorted_ngrams(char_ngrams("cba", 1)), ["a", "b", "c"])
        self.assertEqual(
            sorted_ngrams(token_ngrams("b a c", 2)),
            [("a", "c"), ("b", "a")],
        )

    def test_rejects_non_set(self) -> None:
        with self.assertRaises(TypeError):
            sorted_ngrams(["b", "a"])  # type: ignore[arg-type]


class TestJaccard(unittest.TestCase):
    def test_partial_overlap(self) -> None:
        self.assertEqual(jaccard({1, 2, 3}, {2, 3, 4}), 0.5)

    def test_identical_and_disjoint(self) -> None:
        self.assertEqual(jaccard({"a"}, {"a"}), 1.0)
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_empty_sets(self) -> None:
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard(set(), {"a"}), 0.0)

    def test_symmetric(self) -> None:
        a, b = frozenset("abcde"), frozenset("cdefg")
        self.assertEqual(jaccard(a, b), jaccard(b, a))

    def test_rejects_non_sets(self) -> None:
        with self.assertRaises(TypeError):
            jaccard([1], {1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard({1}, "1")  # type: ignore[arg-type]


class TestCharJaccard(unittest.TestCase):
    def test_normalization_makes_texts_identical(self) -> None:
        self.assertEqual(char_jaccard("Hello   World", "hello world"), 1.0)

    def test_known_score(self) -> None:
        # {"abc", "bcd"} vs {"bcd", "cde"} -> 1 / 3
        self.assertAlmostEqual(char_jaccard("abcd", "bcde"), 1 / 3)

    def test_short_distinct_texts_are_not_identical(self) -> None:
        self.assertEqual(char_jaccard("ab", "cd"), 0.0)

    def test_both_empty(self) -> None:
        self.assertEqual(char_jaccard("", "  "), 1.0)

    def test_deterministic(self) -> None:
        scores = {char_jaccard("night", "nacht", 2) for _ in range(5)}
        self.assertEqual(scores, {1 / 7})

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            char_jaccard("a", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            char_jaccard(1, "a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            char_jaccard("a", "b", 0)


class TestTokenJaccard(unittest.TestCase):
    def test_unigram_score(self) -> None:
        # {the, cat, sat} vs {the, cat, ran} -> 2 / 4
        self.assertEqual(token_jaccard("The cat sat.", "the CAT ran"), 0.5)

    def test_bigram_score(self) -> None:
        # {(a,b),(b,c)} vs {(a,b),(b,d)} -> 1 / 3
        self.assertAlmostEqual(token_jaccard("a b c", "a b d", 2), 1 / 3)

    def test_word_order_matters_for_bigrams_only(self) -> None:
        self.assertEqual(token_jaccard("a b", "b a"), 1.0)
        self.assertEqual(token_jaccard("a b c", "c b a", 2), 0.0)

    def test_punctuation_only_texts(self) -> None:
        self.assertEqual(token_jaccard("...", "!!"), 1.0)
        self.assertEqual(token_jaccard("...", "word"), 0.0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            token_jaccard("a", 3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            token_jaccard("a", "b", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            token_jaccard("a", "b", -2)


if __name__ == "__main__":
    unittest.main()

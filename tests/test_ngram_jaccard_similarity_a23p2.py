import unittest

from repo_ready.ngram_jaccard_similarity_a23p2 import (
    char_jaccard,
    char_ngrams,
    jaccard,
    normalize_text,
    token_jaccard,
    token_ngrams,
    tokenize,
)


class TestNgramJaccard(unittest.TestCase):
    def test_normalize(self) -> None:
        self.assertEqual(normalize_text("  Hello \n\tWORLD "), "hello world")
        self.assertEqual(normalize_text("\uff21"), "a")
        self.assertEqual(normalize_text(""), "")

    def test_tokenize(self) -> None:
        self.assertEqual(tokenize("Hi, there! a_b"), ["hi", "there", "a_b"])

    def test_char_ngrams(self) -> None:
        self.assertEqual(char_ngrams("abcd", 2), frozenset({"ab", "bc", "cd"}))
        self.assertEqual(char_ngrams("aaaa", 2), frozenset({"aa"}))
        self.assertEqual(char_ngrams("ab", 3), frozenset())
        self.assertEqual(char_ngrams("A  b", 3), frozenset({"a b"}))

    def test_token_ngrams(self) -> None:
        self.assertEqual(token_ngrams("a b c", 2), frozenset({("a", "b"), ("b", "c")}))
        self.assertEqual(token_ngrams("a b", 1), frozenset({("a",), ("b",)}))
        self.assertEqual(token_ngrams("a", 2), frozenset())

    def test_jaccard(self) -> None:
        self.assertEqual(jaccard({1, 2}, {2, 3}), 1 / 3)
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard({1}, set()), 0.0)
        self.assertEqual(jaccard({1}, {1}), 1.0)

    def test_char_jaccard(self) -> None:
        self.assertEqual(char_jaccard("Hello", "hello"), 1.0)
        self.assertEqual(char_jaccard("abc", "xyz"), 0.0)
        self.assertEqual(char_jaccard("abcd", "abce", 2), 0.5)
        self.assertEqual(char_jaccard("", ""), 1.0)

    def test_token_jaccard(self) -> None:
        self.assertEqual(token_jaccard("a b c", "A b d"), 0.5)
        self.assertEqual(token_jaccard("a b", "b a"), 1.0)
        self.assertEqual(token_jaccard("a b", "b a", 2), 0.0)

    def test_deterministic(self) -> None:
        self.assertEqual(char_jaccard("kitten", "sitting"), char_jaccard("kitten", "sitting"))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            char_ngrams("abc", 0)
        with self.assertRaises(ValueError):
            token_ngrams("abc", -1)
        with self.assertRaises(TypeError):
            char_ngrams("abc", True)
        with self.assertRaises(TypeError):
            char_ngrams("abc", "2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_text(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            token_jaccard("a", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard([1], {1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

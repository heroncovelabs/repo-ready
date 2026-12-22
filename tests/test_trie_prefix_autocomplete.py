import itertools
import unittest

from repo_ready.trie_prefix_autocomplete import PrefixTrie

WORDS = ["car", "cart", "care", "cat", "dog", "do", "carbon"]


class TestInsertAndLookup(unittest.TestCase):
    def test_insert_reports_new_words(self) -> None:
        trie = PrefixTrie()
        self.assertTrue(trie.insert("car"))
        self.assertFalse(trie.insert("car"))
        self.assertEqual(len(trie), 1)

    def test_constructor_inserts_words_and_skips_duplicates(self) -> None:
        trie = PrefixTrie(WORDS + ["car", "dog"])
        self.assertEqual(len(trie), len(WORDS))

    def test_contains_is_exact_not_prefix(self) -> None:
        trie = PrefixTrie(["cart"])
        self.assertTrue(trie.contains("cart"))
        self.assertFalse(trie.contains("car"))
        self.assertFalse(trie.contains("carts"))
        self.assertFalse(trie.contains("x"))

    def test_in_operator(self) -> None:
        trie = PrefixTrie(["dog"])
        self.assertIn("dog", trie)
        self.assertNotIn("do", trie)
        self.assertNotIn("", trie)
        self.assertNotIn(42, trie)
        self.assertNotIn("\ud800", trie)

    def test_case_sensitive(self) -> None:
        trie = PrefixTrie(["Apple"])
        self.assertTrue(trie.contains("Apple"))
        self.assertFalse(trie.contains("apple"))

    def test_utf8_words(self) -> None:
        trie = PrefixTrie(["café", "日本", "日本語", "🙂ok"])
        self.assertTrue(trie.contains("café"))
        self.assertTrue(trie.contains("日本語"))
        self.assertTrue(trie.contains("🙂ok"))
        self.assertFalse(trie.contains("cafe"))
        self.assertEqual(trie.complete("日"), ["日本", "日本語"])

    def test_single_character_and_whitespace_words(self) -> None:
        trie = PrefixTrie(["a", " ", "a b"])
        self.assertEqual(trie.complete(""), [" ", "a", "a b"])


class TestDelete(unittest.TestCase):
    def test_delete_existing_word(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertTrue(trie.delete("cart"))
        self.assertFalse(trie.contains("cart"))
        self.assertEqual(len(trie), len(WORDS) - 1)
        self.assertEqual(trie.complete("car"), ["car", "carbon", "care"])

    def test_delete_missing_word_returns_false(self) -> None:
        trie = PrefixTrie(["cart"])
        self.assertFalse(trie.delete("car"))
        self.assertFalse(trie.delete("carts"))
        self.assertFalse(trie.delete("zebra"))
        self.assertEqual(len(trie), 1)
        self.assertTrue(trie.contains("cart"))

    def test_delete_twice(self) -> None:
        trie = PrefixTrie(["dog"])
        self.assertTrue(trie.delete("dog"))
        self.assertFalse(trie.delete("dog"))
        self.assertEqual(len(trie), 0)

    def test_delete_prefix_word_keeps_longer_word(self) -> None:
        trie = PrefixTrie(["do", "dog"])
        self.assertTrue(trie.delete("do"))
        self.assertEqual(trie.complete("d"), ["dog"])

    def test_delete_longer_word_keeps_prefix_word(self) -> None:
        trie = PrefixTrie(["do", "dog"])
        self.assertTrue(trie.delete("dog"))
        self.assertEqual(trie.complete("d"), ["do"])

    def test_delete_prunes_empty_branches(self) -> None:
        trie = PrefixTrie(["abc"])
        trie.delete("abc")
        self.assertEqual(trie._root.children, {})
        self.assertEqual(trie.complete("a"), [])

    def test_delete_prunes_only_unshared_suffix(self) -> None:
        trie = PrefixTrie(["abcd", "abx"])
        trie.delete("abcd")
        self.assertEqual(list(trie._root.children["a"].children["b"].children), ["x"])

    def test_reinsert_after_delete(self) -> None:
        trie = PrefixTrie(["dog"])
        trie.delete("dog")
        self.assertTrue(trie.insert("dog"))
        self.assertEqual(trie.complete(""), ["dog"])


class TestComplete(unittest.TestCase):
    def test_sorted_completions(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertEqual(trie.complete("ca"), ["car", "carbon", "care", "cart", "cat"])

    def test_prefix_is_included_when_word(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertEqual(trie.complete("do"), ["do", "dog"])
        self.assertEqual(trie.complete("dog"), ["dog"])

    def test_empty_prefix_returns_all_words_sorted(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertEqual(trie.complete(""), sorted(WORDS))

    def test_unknown_prefix(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertEqual(trie.complete("x"), [])
        self.assertEqual(trie.complete("cartography"), [])

    def test_empty_trie(self) -> None:
        trie = PrefixTrie()
        self.assertEqual(len(trie), 0)
        self.assertEqual(trie.complete(""), [])

    def test_limit(self) -> None:
        trie = PrefixTrie(WORDS)
        self.assertEqual(trie.complete("ca", limit=2), ["car", "carbon"])
        self.assertEqual(trie.complete("ca", limit=0), [])
        self.assertEqual(trie.complete("ca", limit=100), trie.complete("ca"))

    def test_order_is_code_point_and_utf8_byte_order(self) -> None:
        words = ["b", "B", "a", "é", "z", "日", "🙂", "~", "0"]
        result = PrefixTrie(words).complete("")
        self.assertEqual(result, sorted(words))
        self.assertEqual(result, sorted(words, key=lambda w: w.encode("utf-8")))

    def test_deterministic_across_insertion_orders(self) -> None:
        expected = sorted(WORDS[:5])
        for order in itertools.permutations(WORDS[:5]):
            self.assertEqual(PrefixTrie(order).complete(""), expected)

    def test_long_word_does_not_hit_recursion_limit(self) -> None:
        word = "a" * 5000
        trie = PrefixTrie([word])
        self.assertEqual(trie.complete("a"), [word])
        self.assertTrue(trie.delete(word))
        self.assertEqual(len(trie), 0)

    def test_result_is_a_new_list(self) -> None:
        trie = PrefixTrie(["a"])
        trie.complete("").append("b")
        self.assertEqual(trie.complete(""), ["a"])


class TestInvalidInput(unittest.TestCase):
    def setUp(self) -> None:
        self.trie = PrefixTrie(["a"])

    def test_non_string_word_raises_type_error(self) -> None:
        for method in (self.trie.insert, self.trie.delete, self.trie.contains):
            for bad in (None, 1, b"abc", ["a"]):
                with self.subTest(method=method.__name__, bad=bad):
                    with self.assertRaises(TypeError):
                        method(bad)  # type: ignore[arg-type]

    def test_empty_word_raises_value_error(self) -> None:
        for method in (self.trie.insert, self.trie.delete, self.trie.contains):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    method("")

    def test_lone_surrogate_raises_value_error(self) -> None:
        for method in (self.trie.insert, self.trie.delete, self.trie.contains):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "UTF-8"):
                    method("a\udc80")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            self.trie.complete("\ud800")

    def test_constructor_rejects_invalid_words(self) -> None:
        with self.assertRaises(TypeError):
            PrefixTrie(["ok", 3])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            PrefixTrie(["ok", ""])

    def test_non_string_prefix_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            self.trie.complete(None)  # type: ignore[arg-type]

    def test_invalid_limit_raises_value_error(self) -> None:
        for bad in (-1, 1.5, "2", True):
            with self.subTest(limit=bad):
                with self.assertRaisesRegex(ValueError, "limit"):
                    self.trie.complete("", limit=bad)  # type: ignore[arg-type]

    def test_failed_insert_leaves_trie_unchanged(self) -> None:
        with self.assertRaises(ValueError):
            self.trie.insert("b\udc80")
        self.assertEqual(self.trie.complete(""), ["a"])
        self.assertEqual(len(self.trie), 1)


if __name__ == "__main__":
    unittest.main()

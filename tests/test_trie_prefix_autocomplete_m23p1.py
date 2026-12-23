import unittest

from repo_ready.trie_prefix_autocomplete_m23p1 import PrefixTrie

CAFE = "caf\u00e9"  # café
CAFE_GRAVE = "caf\u00e8"  # cafè
JAPAN = "\u65e5\u672c"  # 日本
JAPAN_LANG = "\u65e5\u672c\u8a9e"  # 日本語


class TestInsertDeleteLookup(unittest.TestCase):
    def test_insert_reports_new_words_only(self) -> None:
        trie = PrefixTrie()
        self.assertTrue(trie.insert("apple"))
        self.assertFalse(trie.insert("apple"))
        self.assertEqual(len(trie), 1)

    def test_contains_is_exact_match(self) -> None:
        trie = PrefixTrie(["apple"])
        self.assertTrue(trie.contains("apple"))
        self.assertTrue("apple" in trie)
        self.assertFalse(trie.contains("app"))
        self.assertFalse(trie.contains("apples"))
        self.assertFalse(trie.contains("banana"))

    def test_prefix_and_extension_are_independent(self) -> None:
        trie = PrefixTrie(["app", "apple"])
        self.assertEqual(len(trie), 2)
        self.assertTrue(trie.delete("app"))
        self.assertTrue(trie.contains("apple"))
        self.assertFalse(trie.contains("app"))

    def test_delete_present_and_absent(self) -> None:
        trie = PrefixTrie(["cat"])
        self.assertTrue(trie.delete("cat"))
        self.assertFalse(trie.delete("cat"))
        self.assertFalse(trie.delete("ca"))
        self.assertEqual(len(trie), 0)

    def test_delete_prunes_unused_nodes(self) -> None:
        trie = PrefixTrie(["team"])
        trie.delete("team")
        self.assertEqual(trie._root.children, {})
        self.assertEqual(trie.complete(""), [])

    def test_delete_keeps_shared_branch(self) -> None:
        trie = PrefixTrie(["team", "tea"])
        trie.delete("team")
        self.assertEqual(trie.complete("te"), ["tea"])
        self.assertTrue(trie.contains("tea"))

    def test_unicode_words(self) -> None:
        trie = PrefixTrie([CAFE, JAPAN_LANG])
        self.assertTrue(trie.contains(CAFE))
        self.assertFalse(trie.contains("cafe"))
        self.assertEqual(trie.complete("\u65e5"), [JAPAN_LANG])
        self.assertTrue(trie.delete(CAFE))
        self.assertEqual(len(trie), 1)

    def test_init_from_iterable_counts_unique_words(self) -> None:
        trie = PrefixTrie(["a", "b", "a"])
        self.assertEqual(len(trie), 2)
        self.assertEqual(trie.complete(""), ["a", "b"])


class TestComplete(unittest.TestCase):
    def test_sorted_completions(self) -> None:
        trie = PrefixTrie(["car", "cart", "care", "cat", "dog", "ca"])
        self.assertEqual(trie.complete("ca"), ["ca", "car", "care", "cart", "cat"])
        self.assertEqual(trie.complete("car"), ["car", "care", "cart"])
        self.assertEqual(trie.complete("dog"), ["dog"])

    def test_missing_prefix_returns_empty(self) -> None:
        trie = PrefixTrie(["car"])
        self.assertEqual(trie.complete("cb"), [])
        self.assertEqual(trie.complete("cars"), [])

    def test_empty_prefix_returns_all_sorted(self) -> None:
        trie = PrefixTrie(["b", "a", "ab", "ba"])
        self.assertEqual(trie.complete(), ["a", "ab", "b", "ba"])
        self.assertEqual(trie.complete(""), ["a", "ab", "b", "ba"])

    def test_empty_trie(self) -> None:
        self.assertEqual(PrefixTrie().complete(), [])
        self.assertEqual(PrefixTrie().complete("x"), [])

    def test_prefix_word_comes_before_extensions(self) -> None:
        trie = PrefixTrie(["ab", "a", "aa"])
        self.assertEqual(trie.complete("a"), ["a", "aa", "ab"])

    def test_limit(self) -> None:
        trie = PrefixTrie(["car", "cart", "care", "cat"])
        self.assertEqual(trie.complete("ca", limit=2), ["car", "care"])
        self.assertEqual(trie.complete("ca", limit=1), ["car"])
        self.assertEqual(trie.complete("ca", limit=10), ["car", "care", "cart", "cat"])
        self.assertEqual(trie.complete("ca", limit=0), [])
        self.assertEqual(trie.complete("zz", limit=3), [])

    def test_unicode_code_point_order(self) -> None:
        trie = PrefixTrie([JAPAN_LANG, JAPAN, CAFE, "cafe", CAFE_GRAVE])
        self.assertEqual(
            trie.complete(),
            ["cafe", CAFE_GRAVE, CAFE, JAPAN, JAPAN_LANG],
        )
        self.assertEqual(trie.complete("caf"), ["cafe", CAFE_GRAVE, CAFE])

    def test_deterministic_across_insertion_orders(self) -> None:
        words = ["delta", "alpha", "alphabet", "beta", "gamma"]
        forward = PrefixTrie(words).complete("")
        backward = PrefixTrie(reversed(words)).complete("")
        self.assertEqual(forward, backward)
        self.assertEqual(forward, sorted(words))

    def test_completions_after_delete(self) -> None:
        trie = PrefixTrie(["car", "cart", "cat"])
        trie.delete("cart")
        self.assertEqual(trie.complete("ca"), ["car", "cat"])


class TestValidation(unittest.TestCase):
    def test_word_must_be_str(self) -> None:
        trie = PrefixTrie()
        for bad in (None, 1, b"abc", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    trie.insert(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    trie.delete(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    trie.contains(bad)  # type: ignore[arg-type]

    def test_prefix_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            PrefixTrie().complete(42)  # type: ignore[arg-type]

    def test_empty_word_rejected(self) -> None:
        trie = PrefixTrie()
        with self.assertRaises(ValueError):
            trie.insert("")
        with self.assertRaises(ValueError):
            trie.delete("")
        with self.assertRaises(ValueError):
            trie.contains("")

    def test_lone_surrogate_rejected(self) -> None:
        trie = PrefixTrie()
        with self.assertRaises(ValueError):
            trie.insert("bad\ud800")
        with self.assertRaises(ValueError):
            trie.complete("\ud800")

    def test_limit_validation(self) -> None:
        trie = PrefixTrie(["a"])
        with self.assertRaises(ValueError):
            trie.complete("", limit=-1)
        with self.assertRaises(TypeError):
            trie.complete("", limit=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            trie.complete("", limit=True)  # type: ignore[arg-type]

    def test_failed_insert_leaves_trie_unchanged(self) -> None:
        trie = PrefixTrie(["a"])
        with self.assertRaises(ValueError):
            trie.insert("")
        self.assertEqual(len(trie), 1)
        self.assertEqual(trie.complete(""), ["a"])


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.trie_prefix_autocomplete_c23p1 import PrefixTrie


class TestInsertAndContains(unittest.TestCase):
    def test_insert_reports_new_and_duplicate(self) -> None:
        trie = PrefixTrie()
        self.assertTrue(trie.insert("cat"))
        self.assertFalse(trie.insert("cat"))
        self.assertEqual(len(trie), 1)

    def test_contains_is_exact_match(self) -> None:
        trie = PrefixTrie(["cart"])
        self.assertTrue(trie.contains("cart"))
        self.assertFalse(trie.contains("car"))
        self.assertFalse(trie.contains("carts"))
        self.assertFalse(trie.contains("dog"))

    def test_prefix_word_inserted_after_longer_word(self) -> None:
        trie = PrefixTrie(["cart"])
        self.assertTrue(trie.insert("car"))
        self.assertTrue(trie.contains("car"))
        self.assertTrue(trie.contains("cart"))
        self.assertEqual(len(trie), 2)

    def test_constructor_takes_iterable(self) -> None:
        trie = PrefixTrie(w for w in ("a", "b", "a"))
        self.assertEqual(len(trie), 2)
        self.assertEqual(trie.complete(), ["a", "b"])

    def test_empty_trie(self) -> None:
        trie = PrefixTrie()
        self.assertEqual(len(trie), 0)
        self.assertFalse(trie.contains("a"))
        self.assertEqual(trie.complete(), [])


class TestDelete(unittest.TestCase):
    def test_delete_present_word(self) -> None:
        trie = PrefixTrie(["cat"])
        self.assertTrue(trie.delete("cat"))
        self.assertFalse(trie.contains("cat"))
        self.assertEqual(len(trie), 0)

    def test_delete_missing_word_returns_false(self) -> None:
        trie = PrefixTrie(["cart"])
        self.assertFalse(trie.delete("dog"))
        self.assertFalse(trie.delete("car"))
        self.assertFalse(trie.delete("carts"))
        self.assertEqual(len(trie), 1)

    def test_delete_from_empty_trie(self) -> None:
        self.assertFalse(PrefixTrie().delete("x"))

    def test_delete_twice(self) -> None:
        trie = PrefixTrie(["x"])
        self.assertTrue(trie.delete("x"))
        self.assertFalse(trie.delete("x"))
        self.assertEqual(len(trie), 0)

    def test_delete_longer_keeps_shorter_prefix_word(self) -> None:
        trie = PrefixTrie(["car", "cart"])
        self.assertTrue(trie.delete("cart"))
        self.assertTrue(trie.contains("car"))
        self.assertEqual(trie.complete("car"), ["car"])
        self.assertEqual(len(trie), 1)

    def test_delete_shorter_keeps_longer_word(self) -> None:
        trie = PrefixTrie(["car", "cart"])
        self.assertTrue(trie.delete("car"))
        self.assertFalse(trie.contains("car"))
        self.assertTrue(trie.contains("cart"))
        self.assertEqual(trie.complete("car"), ["cart"])

    def test_delete_prunes_unused_nodes(self) -> None:
        trie = PrefixTrie(["abc"])
        self.assertTrue(trie.delete("abc"))
        self.assertEqual(trie._root.children, {})
        self.assertEqual(trie.complete(), [])

    def test_delete_prunes_only_unused_branch(self) -> None:
        trie = PrefixTrie(["abc", "abd"])
        self.assertTrue(trie.delete("abc"))
        self.assertEqual(trie.complete(), ["abd"])
        self.assertEqual(set(trie._root.children["a"].children["b"].children), {"d"})


class TestCompletions(unittest.TestCase):
    def setUp(self) -> None:
        self.trie = PrefixTrie(["dog", "cat", "car", "cart", "care", "ca", "cot"])

    def test_completions_sorted_and_include_prefix_word(self) -> None:
        self.assertEqual(self.trie.complete("ca"), ["ca", "car", "care", "cart", "cat"])

    def test_completions_for_exact_word_include_itself(self) -> None:
        self.assertEqual(self.trie.complete("car"), ["car", "care", "cart"])

    def test_empty_prefix_lists_everything_sorted(self) -> None:
        self.assertEqual(
            self.trie.complete(""),
            ["ca", "car", "care", "cart", "cat", "cot", "dog"],
        )

    def test_missing_prefix_returns_empty(self) -> None:
        self.assertEqual(self.trie.complete("z"), [])
        self.assertEqual(self.trie.complete("carts"), [])

    def test_completions_do_not_change_trie(self) -> None:
        before = self.trie.complete("")
        self.trie.complete("ca")
        self.assertEqual(self.trie.complete(""), before)
        self.assertEqual(len(self.trie), 7)

    def test_insertion_order_does_not_matter(self) -> None:
        forward = PrefixTrie(["b", "a", "ab", "ba"])
        backward = PrefixTrie(["ba", "ab", "a", "b"])
        self.assertEqual(forward.complete(), backward.complete())
        self.assertEqual(forward.complete(), ["a", "ab", "b", "ba"])

    def test_limit_caps_results(self) -> None:
        self.assertEqual(self.trie.complete("ca", limit=2), ["ca", "car"])
        self.assertEqual(self.trie.complete("", limit=1), ["ca"])

    def test_limit_zero_returns_empty(self) -> None:
        self.assertEqual(self.trie.complete("ca", limit=0), [])

    def test_limit_larger_than_matches_returns_all(self) -> None:
        self.assertEqual(
            self.trie.complete("ca", limit=99),
            ["ca", "car", "care", "cart", "cat"],
        )

    def test_limit_none_means_no_cap(self) -> None:
        self.assertEqual(len(self.trie.complete("", limit=None)), 7)

    def test_invalid_limit_raises(self) -> None:
        for bad in (-1, True, False, 1.5, "2"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                self.trie.complete("c", limit=bad)  # type: ignore[arg-type]


class TestUnicode(unittest.TestCase):
    def test_non_ascii_completions_in_code_point_order(self) -> None:
        trie = PrefixTrie(["café", "cafe", "naïve", "日本語", "日本"])
        self.assertEqual(trie.complete("caf"), ["cafe", "café"])
        self.assertEqual(trie.complete("日"), ["日本", "日本語"])
        self.assertTrue(trie.contains("naïve"))
        self.assertFalse(trie.contains("naive"))

    def test_order_matches_utf8_byte_order(self) -> None:
        trie = PrefixTrie(["é", "z", "€"])
        self.assertEqual(trie.complete(), ["z", "é", "€"])
        self.assertEqual(
            trie.complete(),
            sorted(trie.complete(), key=lambda s: s.encode("utf-8")),
        )

    def test_delete_non_ascii(self) -> None:
        trie = PrefixTrie(["日本", "日本語"])
        self.assertTrue(trie.delete("日本"))
        self.assertEqual(trie.complete("日"), ["日本語"])


class TestInvalidInput(unittest.TestCase):
    def test_empty_word_rejected(self) -> None:
        trie = PrefixTrie()
        for method in (trie.insert, trie.delete, trie.contains):
            with self.subTest(method=method.__name__), self.assertRaises(ValueError):
                method("")

    def test_non_string_word_rejected(self) -> None:
        trie = PrefixTrie()
        for bad in (None, 3, b"abc", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trie.insert(bad)  # type: ignore[arg-type]
        self.assertEqual(len(trie), 0)

    def test_non_utf8_text_rejected(self) -> None:
        trie = PrefixTrie()
        with self.assertRaises(ValueError):
            trie.insert("bad\ud800")
        with self.assertRaises(ValueError):
            trie.complete("bad\ud800")

    def test_non_string_prefix_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PrefixTrie(["a"]).complete(None)  # type: ignore[arg-type]

    def test_constructor_rejects_empty_word(self) -> None:
        with self.assertRaises(ValueError):
            PrefixTrie(["ok", ""])


class TestBoundaries(unittest.TestCase):
    def test_single_character_word(self) -> None:
        trie = PrefixTrie(["x"])
        self.assertTrue(trie.contains("x"))
        self.assertEqual(trie.complete("x"), ["x"])
        self.assertTrue(trie.delete("x"))
        self.assertEqual(len(trie), 0)

    def test_long_word_round_trip(self) -> None:
        word = "a" * 5000
        trie = PrefixTrie([word])
        self.assertTrue(trie.contains(word))
        self.assertEqual(trie.complete("a" * 4999), [word])
        self.assertTrue(trie.delete(word))
        self.assertEqual(trie.complete(), [])

    def test_prefix_that_equals_whole_trie_contents(self) -> None:
        trie = PrefixTrie(["ab"])
        self.assertEqual(trie.complete("ab"), ["ab"])
        self.assertEqual(trie.complete("abc"), [])


if __name__ == "__main__":
    unittest.main()

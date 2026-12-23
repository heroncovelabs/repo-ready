import unittest

from repo_ready.trie_prefix_autocomplete_a23p1 import Trie


class TestTrie(unittest.TestCase):
    def make(self) -> Trie:
        t = Trie()
        for w in ["car", "card", "care", "cat", "dog", "ca"]:
            t.insert(w)
        return t

    def test_insert_and_contains(self) -> None:
        t = self.make()
        self.assertEqual(len(t), 6)
        self.assertTrue(t.contains("card"))
        self.assertIn("ca", t)
        self.assertFalse(t.contains("c"))
        self.assertFalse(t.contains("cards"))

    def test_insert_duplicate(self) -> None:
        t = Trie()
        self.assertTrue(t.insert("a"))
        self.assertFalse(t.insert("a"))
        self.assertEqual(len(t), 1)

    def test_complete_sorted(self) -> None:
        t = self.make()
        self.assertEqual(t.complete("ca"), ["ca", "car", "card", "care", "cat"])
        self.assertEqual(t.complete(), ["ca", "car", "card", "care", "cat", "dog"])
        self.assertEqual(t.complete("x"), [])
        self.assertEqual(t.complete("card"), ["card"])

    def test_insertion_order_independent(self) -> None:
        a, b = Trie(), Trie()
        words = ["b", "a", "ab", "ba"]
        for w in words:
            a.insert(w)
        for w in reversed(words):
            b.insert(w)
        self.assertEqual(a.complete(), b.complete())
        self.assertEqual(a.complete(), ["a", "ab", "b", "ba"])

    def test_limit(self) -> None:
        t = self.make()
        self.assertEqual(t.complete("ca", limit=2), ["ca", "car"])
        self.assertEqual(t.complete("ca", limit=0), [])
        self.assertEqual(t.complete("ca", limit=99), t.complete("ca"))

    def test_delete(self) -> None:
        t = self.make()
        self.assertTrue(t.delete("car"))
        self.assertFalse(t.contains("car"))
        self.assertTrue(t.contains("card"))
        self.assertEqual(t.complete("car"), ["card", "care"])
        self.assertFalse(t.delete("car"))
        self.assertFalse(t.delete("zzz"))
        self.assertFalse(t.delete("c"))
        self.assertEqual(len(t), 5)

    def test_delete_prunes(self) -> None:
        t = Trie()
        t.insert("abc")
        t.delete("abc")
        self.assertEqual(len(t), 0)
        self.assertEqual(t._root.children, {})
        self.assertEqual(t.complete(), [])

    def test_unicode(self) -> None:
        t = Trie()
        for w in ["é", "e", "日本", "日本語", "😀"]:
            t.insert(w)
        self.assertEqual(t.complete("日"), ["日本", "日本語"])
        self.assertEqual(t.complete(), ["e", "é", "日本", "日本語", "😀"])
        self.assertTrue(t.contains("é"))

    def test_invalid_inputs(self) -> None:
        t = Trie()
        for bad in (None, 1, b"a"):
            with self.assertRaises(TypeError):
                t.insert(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                t.contains(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                t.delete(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                t.complete(bad)  # type: ignore[arg-type]
        for fn in (t.insert, t.contains, t.delete):
            with self.assertRaises(ValueError):
                fn("")
            with self.assertRaises(ValueError):
                fn("\ud800")
        with self.assertRaises(ValueError):
            t.complete("\ud800")
        with self.assertRaises(ValueError):
            t.complete("a", limit=-1)
        with self.assertRaises(TypeError):
            t.complete("a", limit="2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            t.complete("a", limit=True)


if __name__ == "__main__":
    unittest.main()

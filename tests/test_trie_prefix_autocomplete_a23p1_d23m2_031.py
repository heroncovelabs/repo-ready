import unittest

from repo_ready.trie_prefix_autocomplete_a23p1_d23m2_031 import Trie


class TestTrie(unittest.TestCase):
    def test_insert_and_contains(self) -> None:
        t = Trie()
        self.assertTrue(t.insert("car"))
        self.assertFalse(t.insert("car"))
        self.assertTrue(t.contains("car"))
        self.assertFalse(t.contains("ca"))
        self.assertFalse(t.contains("cart"))
        self.assertIn("car", t)
        self.assertNotIn(5, t)
        self.assertEqual(len(t), 1)

    def test_completions_sorted(self) -> None:
        t = Trie(["cat", "car", "cart", "dog", "ca"])
        self.assertEqual(t.completions("ca"), ["ca", "car", "cart", "cat"])
        self.assertEqual(t.completions(), ["ca", "car", "cart", "cat", "dog"])
        self.assertEqual(t.completions("x"), [])
        self.assertEqual(t.completions("ca", limit=2), ["ca", "car"])
        self.assertEqual(t.completions("ca", limit=0), [])

    def test_utf8_order(self) -> None:
        t = Trie(["é", "z", "a", "日本", "Z"])
        self.assertEqual(t.completions(), ["Z", "a", "z", "é", "日本"])
        self.assertEqual(t.completions("日"), ["日本"])

    def test_delete(self) -> None:
        t = Trie(["car", "cart"])
        self.assertFalse(t.delete("ca"))
        self.assertFalse(t.delete("dog"))
        self.assertTrue(t.delete("car"))
        self.assertFalse(t.contains("car"))
        self.assertTrue(t.contains("cart"))
        self.assertTrue(t.delete("cart"))
        self.assertEqual(len(t), 0)
        self.assertEqual(t.completions(), [])
        self.assertEqual(t._root.children, {})

    def test_delete_keeps_siblings(self) -> None:
        t = Trie(["ab", "ac"])
        t.delete("ab")
        self.assertEqual(t.completions("a"), ["ac"])

    def test_errors(self) -> None:
        t = Trie()
        with self.assertRaises(TypeError):
            t.insert(1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            t.insert("")
        with self.assertRaises(ValueError):
            t.insert("\ud800")
        with self.assertRaises(ValueError):
            t.contains("")
        with self.assertRaises(ValueError):
            t.delete("")
        with self.assertRaises(TypeError):
            t.completions(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            t.completions("a", limit=-1)
        with self.assertRaises(TypeError):
            t.completions("a", limit="2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            t.completions("a", limit=True)
        with self.assertRaises(TypeError):
            Trie("abc")


if __name__ == "__main__":
    unittest.main()

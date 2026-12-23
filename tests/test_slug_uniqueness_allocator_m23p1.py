import unittest

from repo_ready.slug_uniqueness_allocator_m23p1 import (
    SlugAllocator,
    SlugError,
    allocate_slugs,
    slugify,
)


class TestSlugify(unittest.TestCase):
    def test_lowercases_and_joins_words(self) -> None:
        self.assertEqual(slugify("Hello World"), "hello-world")
        self.assertEqual(slugify("Release 2 Notes"), "release-2-notes")

    def test_collapses_and_trims_separators(self) -> None:
        self.assertEqual(slugify("  --Hello,,  __World!!  "), "hello-world")
        self.assertEqual(slugify("a/b?c=d&e#f%g"), "a-b-c-d-e-f-g")

    def test_folds_unicode_to_ascii(self) -> None:
        self.assertEqual(slugify("Crème Brûlée"), "creme-brulee")
        self.assertEqual(slugify("Cre\u0300me"), "creme")
        self.assertEqual(slugify("Straße"), "strasse")
        self.assertEqual(slugify("ﬁle １２"), "file-12")
        self.assertEqual(slugify("İstanbul"), "istanbul")

    def test_unmappable_characters_separate_words(self) -> None:
        self.assertEqual(slugify("left\u2014right"), "left-right")
        self.assertEqual(slugify("abc 日本 def"), "abc-def")

    def test_text_without_ascii_content_is_rejected(self) -> None:
        for text in ("", "   ", "---", "!?", "日本"):
            with self.subTest(text=text), self.assertRaises(SlugError):
                slugify(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, b"abc"):
            with self.subTest(value=value), self.assertRaises(SlugError):
                slugify(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SlugError, ValueError))


class TestSlugAllocator(unittest.TestCase):
    def test_collisions_get_increasing_suffixes(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.allocate("Post"), "post")
        self.assertEqual(allocator.allocate("post"), "post-2")
        self.assertEqual(allocator.allocate("POST!"), "post-3")

    def test_reserved_slugs_are_skipped(self) -> None:
        allocator = SlugAllocator(["post", "post-3", "post"])
        self.assertEqual(allocator.allocate("Post"), "post-2")
        self.assertEqual(allocator.allocate("Post"), "post-4")

    def test_free_base_is_used_even_if_suffixes_are_taken(self) -> None:
        allocator = SlugAllocator(["post-2"])
        self.assertEqual(allocator.allocate("post"), "post")
        self.assertEqual(allocator.allocate("post"), "post-3")

    def test_literal_suffixed_text_does_not_duplicate(self) -> None:
        allocator = SlugAllocator()
        results = [allocator.allocate(t) for t in ("a", "a", "a 2", "a")]
        self.assertEqual(results, ["a", "a-2", "a-2-2", "a-3"])

    def test_failed_allocation_reserves_nothing(self) -> None:
        allocator = SlugAllocator()
        with self.assertRaises(SlugError):
            allocator.allocate("!!!")
        self.assertEqual(allocator.allocate("x"), "x")

    def test_invalid_existing_container_is_rejected(self) -> None:
        for value in ("post", b"post", None, 5):
            with self.subTest(value=value), self.assertRaises(SlugError):
                SlugAllocator(value)  # type: ignore[arg-type]

    def test_invalid_existing_entry_is_rejected(self) -> None:
        for entry in ("", "Post", "a b", "-a", "a-", "a--b", "é", "a\n", 1):
            with self.subTest(entry=entry), self.assertRaises(SlugError):
                SlugAllocator([entry])  # type: ignore[list-item]


class TestAllocateSlugs(unittest.TestCase):
    def test_preserves_input_order_and_is_deterministic(self) -> None:
        texts = ["B", "A", "b"]
        expected = ("b", "a", "b-2")
        self.assertEqual(allocate_slugs(texts), expected)
        self.assertEqual(allocate_slugs(texts), expected)

    def test_accepts_generators_and_existing(self) -> None:
        result = allocate_slugs((t for t in ["a", "a"]), existing=iter(["a"]))
        self.assertEqual(result, ("a-2", "a-3"))

    def test_empty_input(self) -> None:
        self.assertEqual(allocate_slugs([]), ())

    def test_invalid_texts_are_rejected(self) -> None:
        for value in ("abc", b"abc", None, 5, ["ok", ""], ["ok", None]):
            with self.subTest(value=value), self.assertRaises(SlugError):
                allocate_slugs(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

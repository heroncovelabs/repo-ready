import unittest

from repo_ready.slug_uniqueness_allocator_a23p1_d23m2_055 import (
    SlugAllocator,
    slugify,
    validate_slug,
)


class TestSlugify(unittest.TestCase):
    def test_basic_words(self) -> None:
        self.assertEqual(slugify("Hello World"), "hello-world")

    def test_collapses_punctuation_and_whitespace(self) -> None:
        self.assertEqual(slugify("  Hello,   World!!  "), "hello-world")

    def test_strips_leading_and_trailing_hyphens(self) -> None:
        self.assertEqual(slugify("---a---"), "a")

    def test_accents_are_transliterated(self) -> None:
        self.assertEqual(slugify("Café Déjà vu"), "cafe-deja-vu")

    def test_digits_and_dots(self) -> None:
        self.assertEqual(slugify("v1.2.3"), "v1-2-3")

    def test_digits_only(self) -> None:
        self.assertEqual(slugify("2024"), "2024")

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            slugify("")

    def test_only_symbols_rejected(self) -> None:
        with self.assertRaises(ValueError):
            slugify("!!! ???")

    def test_non_ascii_only_rejected(self) -> None:
        with self.assertRaises(ValueError):
            slugify("日本語")

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            slugify(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            slugify(3)  # type: ignore[arg-type]


class TestValidateSlug(unittest.TestCase):
    def test_valid_slugs_returned_unchanged(self) -> None:
        self.assertEqual(validate_slug("abc"), "abc")
        self.assertEqual(validate_slug("a-b-2"), "a-b-2")
        self.assertEqual(validate_slug("42"), "42")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_slug("")

    def test_invalid_shapes_rejected(self) -> None:
        for bad in ["Foo", "a_b", "a b", "-a", "a-", "a--b", "café", "a/b"]:
            with self.subTest(slug=bad):
                with self.assertRaises(ValueError):
                    validate_slug(bad)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            validate_slug(5)  # type: ignore[arg-type]


class TestAllocate(unittest.TestCase):
    def test_first_allocation_is_base(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.allocate("Hello World"), "hello-world")

    def test_collisions_get_sequential_suffixes(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.allocate("Hello World"), "hello-world")
        self.assertEqual(allocator.allocate("Hello World"), "hello-world-2")
        self.assertEqual(allocator.allocate("hello  world!"), "hello-world-3")
        self.assertEqual(len(allocator), 3)

    def test_distinct_bases_do_not_collide(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.allocate("Foo"), "foo")
        self.assertEqual(allocator.allocate("Bar"), "bar")
        self.assertEqual(allocator.allocate("Foo Bar"), "foo-bar")

    def test_numeric_base_collides(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.allocate("2"), "2")
        self.assertEqual(allocator.allocate("2"), "2-2")

    def test_reserved_slug_forces_suffix(self) -> None:
        allocator = SlugAllocator(["foo"])
        self.assertEqual(allocator.allocate("Foo"), "foo-2")
        self.assertEqual(allocator.allocate("Foo"), "foo-3")

    def test_reserved_suffix_is_skipped(self) -> None:
        allocator = SlugAllocator(["foo-2"])
        self.assertEqual(allocator.allocate("foo"), "foo")
        self.assertEqual(allocator.allocate("foo"), "foo-3")

    def test_invalid_text_reserves_nothing(self) -> None:
        allocator = SlugAllocator()
        with self.assertRaises(ValueError):
            allocator.allocate("!!!")
        self.assertEqual(len(allocator), 0)
        self.assertEqual(allocator.allocate("ok"), "ok")

    def test_non_str_text_rejected(self) -> None:
        allocator = SlugAllocator()
        with self.assertRaises(TypeError):
            allocator.allocate(None)  # type: ignore[arg-type]

    def test_allocators_are_independent(self) -> None:
        first = SlugAllocator()
        second = SlugAllocator()
        self.assertEqual(first.allocate("x"), "x")
        self.assertEqual(second.allocate("x"), "x")


class TestReserve(unittest.TestCase):
    def test_reserve_returns_slug_and_marks_taken(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(allocator.reserve("docs"), "docs")
        self.assertIn("docs", allocator)
        self.assertEqual(allocator.allocate("Docs"), "docs-2")

    def test_contains_is_false_for_unknown(self) -> None:
        allocator = SlugAllocator()
        self.assertNotIn("docs", allocator)
        self.assertNotIn(None, allocator)

    def test_duplicate_reserve_rejected(self) -> None:
        allocator = SlugAllocator(["docs"])
        with self.assertRaises(ValueError):
            allocator.reserve("docs")

    def test_duplicate_in_constructor_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlugAllocator(["a", "a"])

    def test_invalid_reserve_rejected(self) -> None:
        allocator = SlugAllocator()
        with self.assertRaises(ValueError):
            allocator.reserve("Not Valid")
        with self.assertRaises(ValueError):
            allocator.reserve("")
        with self.assertRaises(TypeError):
            allocator.reserve(1)  # type: ignore[arg-type]
        self.assertEqual(len(allocator), 0)


if __name__ == "__main__":
    unittest.main()

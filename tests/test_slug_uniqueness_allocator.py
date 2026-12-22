import unittest

from repo_ready.slug_uniqueness_allocator import (
    SlugAllocator,
    SlugError,
    allocate_slugs,
    slugify,
)


class TestSlugify(unittest.TestCase):
    def test_lowercases_and_collapses_separators(self) -> None:
        self.assertEqual(slugify("  Hello,  World_v2! "), "hello-world-v2")
        self.assertEqual(slugify("--a//b?c=d#e%f--"), "a-b-c-d-e-f")

    def test_folds_unicode_to_ascii(self) -> None:
        self.assertEqual(slugify("Crème Brûlée"), "creme-brulee")
        self.assertEqual(slugify("Cre\u0300me"), "creme")
        self.assertEqual(slugify("Straße"), "strasse")
        self.assertEqual(slugify("ＡＢＣ １２"), "abc-12")
        self.assertEqual(slugify("Acme™"), "acmetm")
        self.assertEqual(slugify("İstanbul"), "istanbul")

    def test_non_decomposable_characters_separate_words(self) -> None:
        self.assertEqual(slugify("a日本b"), "a-b")

    def test_returns_empty_when_nothing_usable(self) -> None:
        for text in ("", "   ", "!!!", "日本"):
            with self.subTest(text=text):
                self.assertEqual(slugify(text), "")

    def test_truncation_leaves_no_trailing_hyphen(self) -> None:
        self.assertEqual(slugify("alpha beta", max_length=6), "alpha")
        self.assertEqual(slugify("alpha beta", max_length=7), "alpha-b")

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(SlugError):
            slugify(None)  # type: ignore[arg-type]
        for bad in (0, -1, True, 1.5, "3"):
            with self.subTest(bad=bad), self.assertRaises(SlugError):
                slugify("a", max_length=bad)  # type: ignore[arg-type]


class TestSlugAllocator(unittest.TestCase):
    def test_suffixes_collisions_in_order(self) -> None:
        allocator = SlugAllocator()
        self.assertEqual(
            [allocator.allocate(text) for text in ("Report", "report", "REPORT!")],
            ["report", "report-2", "report-3"],
        )

    def test_skips_suffixes_taken_by_literal_names(self) -> None:
        self.assertEqual(
            allocate_slugs(["a 2", "a", "a", "a", "a 3"]),
            ("a-2", "a", "a-3", "a-4", "a-3-2"),
        )

    def test_reserved_slugs_are_never_issued(self) -> None:
        allocator = SlugAllocator(["api", "api-2"])
        allocator.reserve("api-4")
        allocator.reserve("api-4")
        self.assertEqual(allocator.allocate("API"), "api-3")
        self.assertEqual(allocator.allocate("API"), "api-5")

    def test_reservation_after_allocation_is_honored(self) -> None:
        allocator = SlugAllocator()
        allocator.allocate("x")
        allocator.allocate("x")
        allocator.reserve("x-3")
        self.assertEqual(allocator.allocate("x"), "x-4")

    def test_contains_reports_taken_slugs(self) -> None:
        allocator = SlugAllocator(["old"])
        allocator.allocate("New")
        self.assertIn("old", allocator)
        self.assertIn("new", allocator)
        self.assertNotIn("other", allocator)

    def test_empty_text_uses_fallback(self) -> None:
        self.assertEqual(allocate_slugs(["", "???"]), ("item", "item-2"))
        self.assertEqual(allocate_slugs(["!"], fallback="page"), ("page",))

    def test_max_length_includes_suffix(self) -> None:
        slugs = allocate_slugs(["abcdef"] * 11, max_length=6)
        self.assertEqual(slugs[:3], ("abcdef", "abcd-2", "abcd-3"))
        self.assertEqual(slugs[-2:], ("abc-10", "abc-11"))

    def test_truncated_stem_drops_trailing_hyphen(self) -> None:
        self.assertEqual(
            allocate_slugs(["ab cd"] * 2, max_length=5), ("ab-cd", "ab-2")
        )

    def test_different_names_truncating_alike_stay_unique(self) -> None:
        self.assertEqual(
            allocate_slugs(["abcdef", "abcdxy", "abcdzz"], max_length=4),
            ("abcd", "ab-2", "ab-3"),
        )

    def test_raises_when_suffix_cannot_fit(self) -> None:
        allocator = SlugAllocator(max_length=3, fallback="x")
        issued = [allocator.allocate("a") for _ in range(9)]
        self.assertEqual(issued[-1], "a-9")
        for _ in range(2):
            with self.assertRaises(SlugError):
                allocator.allocate("a")
        self.assertNotIn("-10", allocator)
        self.assertEqual(allocator.allocate("b"), "b")

    def test_long_reserved_slug_is_accepted(self) -> None:
        allocator = SlugAllocator(["much-too-long"], max_length=4)
        self.assertIn("much-too-long", allocator)

    def test_rejects_invalid_configuration(self) -> None:
        for kwargs in (
            {"reserved": "abc"},
            {"reserved": ["Not A Slug"]},
            {"reserved": ["a--b"]},
            {"reserved": ["a\n"]},
            {"reserved": [None]},
            {"fallback": ""},
            {"fallback": "-x"},
            {"max_length": 0},
            {"max_length": 3},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(SlugError):
                SlugAllocator(**kwargs)  # type: ignore[arg-type]


class TestAllocateSlugs(unittest.TestCase):
    def test_is_deterministic_and_accepts_iterators(self) -> None:
        names = ["B", "a", "b", "A"]
        expected = ("b", "a", "b-2", "a-2")
        self.assertEqual(allocate_slugs(iter(names)), expected)
        self.assertEqual(allocate_slugs(names), expected)

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(SlugError):
            allocate_slugs("abc")


if __name__ == "__main__":
    unittest.main()

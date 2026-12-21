import unittest

from repo_ready.ontology_utils_entity_slug_normalizer import (
    MAX_SLUG_LENGTH,
    EntitySlug,
    SlugError,
    assign_slugs,
    build_entity_slugs,
    normalize_slug,
)


class NormalizeSlugTests(unittest.TestCase):
    def test_basic_folding(self):
        self.assertEqual(normalize_slug("Public Repo"), "public-repo")
        self.assertEqual(normalize_slug("  Graded__Core/API  "), "graded-core-api")
        self.assertEqual(normalize_slug("a---b"), "a-b")

    def test_accents_and_compat_forms(self):
        self.assertEqual(normalize_slug("Café Résumé"), "cafe-resume")
        self.assertEqual(normalize_slug("ＡＢＣ１"), "abc1")

    def test_idempotent(self):
        once = normalize_slug("Private Repo: Scan v2!")
        self.assertEqual(normalize_slug(once), once)

    def test_truncation_has_no_trailing_dash(self):
        self.assertEqual(normalize_slug("abc def ghi", max_length=4), "abc")
        self.assertLessEqual(len(normalize_slug("x" * 200)), MAX_SLUG_LENGTH)

    def test_invalid_inputs(self):
        for bad in ("", "   ", "---", "!!!", "日本"):
            with self.assertRaises(SlugError):
                normalize_slug(bad)
        for bad in (None, 3, b"x"):
            with self.assertRaises(SlugError):
                normalize_slug(bad)  # type: ignore[arg-type]
        for bad in (0, -1, True, "5"):
            with self.assertRaises(SlugError):
                normalize_slug("ok", max_length=bad)  # type: ignore[arg-type]


class AssignSlugsTests(unittest.TestCase):
    def test_unique_identifiers_keep_plain_slug(self):
        result = assign_slugs(["Public Repo", "private_repo"])
        self.assertEqual(result, {"Public Repo": "public-repo", "private_repo": "private-repo"})

    def test_collisions_get_distinct_stable_slugs(self):
        ids = ["Graded Core", "graded-core", "graded_core"]
        result = assign_slugs(ids)
        self.assertEqual(len(set(result.values())), 3)
        for slug in result.values():
            self.assertTrue(slug.startswith("graded-core-"))
        self.assertEqual(result, assign_slugs(reversed(ids)))
        self.assertEqual(result, assign_slugs(ids + ids))

    def test_suffix_does_not_depend_on_other_members(self):
        small = assign_slugs(["A b", "a-b"])
        large = assign_slugs(["A b", "a-b", "a_b"])
        self.assertEqual(small["A b"], large["A b"])

    def test_plain_slug_never_stolen_by_suffixed(self):
        suffixed = assign_slugs(["x y", "x-y"])["x y"]
        result = assign_slugs(["x y", "x-y", suffixed])
        self.assertEqual(len(set(result.values())), 3)
        self.assertEqual(result[suffixed], suffixed)

    def test_kind_changes_suffix(self):
        ids = ["a b", "a-b"]
        self.assertNotEqual(
            assign_slugs(ids, kind="subsystem"), assign_slugs(ids, kind="capability")
        )

    def test_length_bound_with_collisions(self):
        ids = ["x" * 100 + " one", "x" * 100 + "_one"]
        result = assign_slugs(ids, max_length=20)
        self.assertEqual(len(set(result.values())), 2)
        for slug in result.values():
            self.assertLessEqual(len(slug), 20)

    def test_errors(self):
        with self.assertRaises(SlugError):
            assign_slugs(["ok"], kind="team")
        with self.assertRaises(SlugError):
            assign_slugs(["ok", "!!!"])
        with self.assertRaises(SlugError):
            assign_slugs(["ok", 5])  # type: ignore[list-item]

    def test_empty(self):
        self.assertEqual(assign_slugs([]), {})


class BuildEntitySlugsTests(unittest.TestCase):
    def test_cross_kind_collision(self):
        out = build_entity_slugs(
            [("repository", "Graded"), ("capability", "graded"), ("subsystem", "Other")]
        )
        slugs = [e.slug for e in out]
        self.assertEqual(len(set(slugs)), 3)
        self.assertIn("other", slugs)
        self.assertIsInstance(out[0], EntitySlug)

    def test_deterministic_and_deduplicated(self):
        pairs = [("repository", "Public Repo"), ("subsystem", "Public Repo")]
        self.assertEqual(
            build_entity_slugs(pairs), build_entity_slugs(list(reversed(pairs)) + pairs)
        )

    def test_unknown_kind(self):
        with self.assertRaises(SlugError):
            build_entity_slugs([("team", "x")])


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.cockpit_scope import audit_step_scopes, normalize_posix_path


class TestNormalizePosixPath(unittest.TestCase):
    def test_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_posix_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_posix_path("docs/./x.md"), "docs/x.md")

    def test_root_spellings_become_dot(self) -> None:
        for root in (".", "./", "/./", "//"):
            with self.subTest(root=root):
                self.assertEqual(normalize_posix_path(root), ".")

    def test_rejects_blank_and_non_string(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_posix_path(bad)
        with self.assertRaises(ValueError):
            normalize_posix_path(None)  # type: ignore[arg-type]


class TestAuditDisjoint(unittest.TestCase):
    def test_disjoint_steps_are_ok(self) -> None:
        result = audit_step_scopes(
            {
                "api": ["src/api/a.py", "src/api/b.py"],
                "cli": ["src/cli.py"],
                "docs": ["docs/index.md"],
            }
        )
        self.assertEqual(
            result, {"ok": True, "collisions": [], "invalid_paths": []}
        )

    def test_empty_mapping_is_ok(self) -> None:
        self.assertEqual(
            audit_step_scopes({}),
            {"ok": True, "collisions": [], "invalid_paths": []},
        )

    def test_step_with_no_paths_is_ok(self) -> None:
        result = audit_step_scopes({"a": [], "b": ["x.py"]})
        self.assertTrue(result["ok"])

    def test_repeated_path_within_one_step_is_not_a_collision(self) -> None:
        result = audit_step_scopes({"a": ["src/x.py", "./src/x.py"], "b": ["y.py"]})
        self.assertEqual(result["collisions"], [])
        self.assertTrue(result["ok"])


class TestCollisions(unittest.TestCase):
    def test_shared_file_is_reported(self) -> None:
        result = audit_step_scopes({"a": ["src/x.py"], "b": ["src/x.py", "y.py"]})
        self.assertEqual(
            result, {"ok": False, "collisions": ["src/x.py"], "invalid_paths": []}
        )

    def test_collision_after_normalization(self) -> None:
        result = audit_step_scopes({"a": ["./src//x.py"], "b": ["src/x.py/"]})
        self.assertEqual(result["collisions"], ["src/x.py"])
        self.assertFalse(result["ok"])

    def test_collisions_are_sorted_and_unique(self) -> None:
        result = audit_step_scopes(
            {
                "a": ["z.py", "m.py", "a.py"],
                "b": ["a.py", "z.py", "m.py"],
                "c": ["m.py"],
            }
        )
        self.assertEqual(result["collisions"], ["a.py", "m.py", "z.py"])

    def test_directory_entries_are_not_expanded(self) -> None:
        # Only exact normalized paths are compared, so "src" and "src/x.py"
        # are distinct entries and do not collide.
        result = audit_step_scopes({"a": ["src"], "b": ["src/x.py"]})
        self.assertEqual(result["collisions"], [])
        self.assertTrue(result["ok"])

    def test_root_collides_only_with_root(self) -> None:
        result = audit_step_scopes({"a": ["."], "b": ["./"]})
        self.assertEqual(result["collisions"], ["."])


class TestTraversal(unittest.TestCase):
    def test_parent_segment_is_invalid(self) -> None:
        result = audit_step_scopes({"a": ["../etc/passwd"], "b": ["x.py"]})
        self.assertEqual(
            result,
            {"ok": False, "collisions": [], "invalid_paths": ["a:../etc/passwd"]},
        )

    def test_parent_segment_in_middle_is_invalid(self) -> None:
        result = audit_step_scopes({"a": ["src/../../x"]})
        self.assertEqual(result["invalid_paths"], ["a:src/../../x"])
        self.assertFalse(result["ok"])

    def test_leading_slash_is_invalid(self) -> None:
        result = audit_step_scopes({"a": ["/abs/file.py"]})
        self.assertEqual(result["invalid_paths"], ["a:/abs/file.py"])
        self.assertFalse(result["ok"])

    def test_invalid_paths_are_sorted(self) -> None:
        result = audit_step_scopes({"b": ["/z"], "a": ["../q", "/m"]})
        self.assertEqual(result["invalid_paths"], ["a:../q", "a:/m", "b:/z"])

    def test_invalid_path_is_excluded_from_collisions(self) -> None:
        result = audit_step_scopes({"a": ["../x"], "b": ["../x"]})
        self.assertEqual(result["collisions"], [])
        self.assertEqual(result["invalid_paths"], ["a:../x", "b:../x"])

    def test_dot_names_that_are_not_parent_are_valid(self) -> None:
        result = audit_step_scopes({"a": ["..x/file.py", "src/.hidden"]})
        self.assertTrue(result["ok"])
        self.assertEqual(result["invalid_paths"], [])


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(ValueError):
            audit_step_scopes([("a", ["x"])])  # type: ignore[arg-type]

    def test_rejects_blank_step_name(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit_step_scopes({name: ["x.py"]})

    def test_rejects_string_instead_of_list(self) -> None:
        with self.assertRaises(ValueError):
            audit_step_scopes({"a": "x.py"})  # type: ignore[dict-item]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(ValueError):
            audit_step_scopes({"a": [3]})  # type: ignore[list-item]

    def test_rejects_blank_path(self) -> None:
        with self.assertRaises(ValueError):
            audit_step_scopes({"a": ["  "]})


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.path_posix_normalizer_n23p1 import normalize_relative_posix_path


class TestNormalizeHappyPaths(unittest.TestCase):
    def test_already_normal_paths_are_unchanged(self) -> None:
        for path in ("a", "a/b", "a/b/c.txt", "src/repo_ready/cli.py"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), path)

    def test_collapses_duplicate_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a//b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a///b////c"), "a/b/c")

    def test_drops_trailing_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/b/"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a/b///"), "a/b")

    def test_removes_current_directory_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("./a"), "a")
        self.assertEqual(normalize_relative_posix_path("a/./b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a/b/."), "a/b")
        self.assertEqual(normalize_relative_posix_path("././a/./././b"), "a/b")

    def test_resolves_parent_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/b/../c"), "a/c")
        self.assertEqual(normalize_relative_posix_path("a/b/c/../../d"), "a/d")
        self.assertEqual(normalize_relative_posix_path("a/b/.."), "a")

    def test_mixed_normalization(self) -> None:
        self.assertEqual(
            normalize_relative_posix_path(".//a/./b//../c/./d/"), "a/c/d"
        )


class TestNormalizeEdgeCases(unittest.TestCase):
    def test_paths_reducing_to_nothing_become_dot(self) -> None:
        for path in (".", "./", ".//.", "a/..", "a/b/../..", "a/./../"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), ".")

    def test_parent_after_returning_to_root_is_allowed_when_balanced(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/../b"), "b")
        self.assertEqual(normalize_relative_posix_path("a/../b/../c/d"), "c/d")

    def test_dot_prefixed_names_are_regular_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path(".git/config"), ".git/config")
        self.assertEqual(normalize_relative_posix_path("a/.../b"), "a/.../b")
        self.assertEqual(normalize_relative_posix_path("a/..b/c"), "a/..b/c")
        self.assertEqual(normalize_relative_posix_path("a/b../c"), "a/b../c")

    def test_backslash_and_spaces_are_kept_verbatim(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a\\b/c"), "a\\b/c")
        self.assertEqual(normalize_relative_posix_path(" a / b "), " a / b ")

    def test_unicode_segments_are_preserved(self) -> None:
        self.assertEqual(normalize_relative_posix_path("dír//ファイル/./x"), "dír/ファイル/x")

    def test_output_is_deterministic_and_idempotent(self) -> None:
        path = "x//y/./z/../w/"
        first = normalize_relative_posix_path(path)
        self.assertEqual(first, "x/y/w")
        self.assertEqual(normalize_relative_posix_path(path), first)
        self.assertEqual(normalize_relative_posix_path(first), first)


class TestNormalizeErrors(unittest.TestCase):
    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"a/b", 42, ["a", "b"], bytearray(b"a")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_relative_posix_path(value)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            normalize_relative_posix_path("")

    def test_rejects_nul_bytes(self) -> None:
        for path in ("\0", "a\0b", "a/\0/b", "a/b\0"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "NUL"):
                    normalize_relative_posix_path(path)

    def test_nul_check_runs_before_other_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "NUL"):
            normalize_relative_posix_path("/\0")

    def test_rejects_absolute_paths(self) -> None:
        for path in ("/", "/a", "//a/b", "/a/../b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "relative"):
                    normalize_relative_posix_path(path)

    def test_rejects_root_escapes(self) -> None:
        for path in ("..", "../a", "a/../..", "a/b/../../../c", "./..", "a/../../b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "escapes"):
                    normalize_relative_posix_path(path)

    def test_escape_is_refused_even_if_later_segments_rebalance(self) -> None:
        with self.assertRaisesRegex(ValueError, "escapes"):
            normalize_relative_posix_path("../a/b/..")


if __name__ == "__main__":
    unittest.main()

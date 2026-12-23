import unittest

from repo_ready.path_posix_normalizer_c23p1 import (
    PathNormalizationError,
    normalize_relative_posix_path,
)


class TestNormalizeRelativePosixPath(unittest.TestCase):
    def test_already_normal_paths_are_unchanged(self) -> None:
        for path in ("a", "a/b", "src/pkg/mod.py", ".hidden", "a/.b/c"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), path)

    def test_collapses_duplicate_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a//b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a///b////c"), "a/b/c")

    def test_drops_trailing_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/"), "a")
        self.assertEqual(normalize_relative_posix_path("a/b//"), "a/b")

    def test_drops_current_directory_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("./a"), "a")
        self.assertEqual(normalize_relative_posix_path("a/./b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a/b/."), "a/b")
        self.assertEqual(normalize_relative_posix_path("././a/./."), "a")

    def test_resolves_parent_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/../b"), "b")
        self.assertEqual(normalize_relative_posix_path("a/b/../c"), "a/c")
        self.assertEqual(normalize_relative_posix_path("a/b/c/../../d"), "a/d")
        self.assertEqual(normalize_relative_posix_path("a/b/.."), "a")

    def test_combined_normalization(self) -> None:
        self.assertEqual(
            normalize_relative_posix_path(".//a//./b/../c//d/./"), "a/c/d"
        )

    def test_root_spellings_become_dot(self) -> None:
        for path in (".", "./", "./.", ".//.", "a/..", "a/b/../..", "a/./../"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), ".")

    def test_dot_like_names_are_ordinary_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("..."), "...")
        self.assertEqual(normalize_relative_posix_path("a/..b/c."), "a/..b/c.")
        self.assertEqual(normalize_relative_posix_path(".../.."), ".")

    def test_preserves_backslashes_spaces_and_unicode(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a\\b//c"), "a\\b/c")
        self.assertEqual(normalize_relative_posix_path(" a /b "), " a /b ")
        self.assertEqual(normalize_relative_posix_path("dír//ファイル"), "dír/ファイル")

    def test_is_idempotent_and_deterministic(self) -> None:
        for path in ("a//b/./c/../d/", ".", "x/../y", "a\\b"):
            with self.subTest(path=path):
                once = normalize_relative_posix_path(path)
                self.assertEqual(normalize_relative_posix_path(once), once)
                self.assertEqual(normalize_relative_posix_path(path), once)

    def test_rejects_root_escapes(self) -> None:
        for path in ("..", "../a", "./..", "a/../..", "a/b/../../../c", "a/../../b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathNormalizationError, "escapes"):
                    normalize_relative_posix_path(path)

    def test_rejects_escape_even_if_later_segments_return(self) -> None:
        with self.assertRaises(PathNormalizationError):
            normalize_relative_posix_path("../a/../a")

    def test_rejects_absolute_paths(self) -> None:
        for path in ("/", "/a", "//a/b", "/./a"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathNormalizationError, "relative"):
                    normalize_relative_posix_path(path)

    def test_rejects_nul_bytes(self) -> None:
        for path in ("\0", "a\0b", "a/\0", "/\0"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathNormalizationError, "NUL"):
                    normalize_relative_posix_path(path)

    def test_rejects_empty_path(self) -> None:
        with self.assertRaisesRegex(PathNormalizationError, "empty"):
            normalize_relative_posix_path("")

    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"a/b", 1, ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_relative_posix_path(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))


if __name__ == "__main__":
    unittest.main()

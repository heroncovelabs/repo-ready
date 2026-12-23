import unittest

from repo_ready.path_posix_normalizer_m23p1 import (
    PathNormalizationError,
    normalize_relative_posix_path,
)


class TestNormalizeRelativePosixPath(unittest.TestCase):
    def test_already_normal_paths_are_unchanged(self) -> None:
        for path in ("a", "a/b", "src/pkg/module.py", ".hidden", "a/.b/c.d"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), path)

    def test_collapses_duplicate_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a//b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a///b////c"), "a/b/c")

    def test_strips_trailing_slashes(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/b/"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a/b///"), "a/b")

    def test_drops_current_directory_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("./a"), "a")
        self.assertEqual(normalize_relative_posix_path("a/./b"), "a/b")
        self.assertEqual(normalize_relative_posix_path("a/b/."), "a/b")
        self.assertEqual(normalize_relative_posix_path("././a/././b/."), "a/b")

    def test_resolves_parent_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a/b/../c"), "a/c")
        self.assertEqual(normalize_relative_posix_path("a/b/c/../../d"), "a/d")
        self.assertEqual(normalize_relative_posix_path("a/../b"), "b")
        self.assertEqual(normalize_relative_posix_path("a/b/.."), "a")

    def test_combined_normalization(self) -> None:
        self.assertEqual(
            normalize_relative_posix_path(".//a//./b/../c//d/./../e/"), "a/c/e"
        )

    def test_root_spellings_become_dot(self) -> None:
        for path in (".", "./", "./.", ".//./", "a/..", "a/b/../..", "a/./../"):
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), ".")

    def test_dot_like_names_are_regular_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("..."), "...")
        self.assertEqual(normalize_relative_posix_path("a/.../b"), "a/.../b")
        self.assertEqual(normalize_relative_posix_path("..a/b.."), "..a/b..")
        self.assertEqual(normalize_relative_posix_path("a/. /b"), "a/. /b")

    def test_preserves_backslashes_and_whitespace(self) -> None:
        self.assertEqual(normalize_relative_posix_path("a\\b"), "a\\b")
        self.assertEqual(normalize_relative_posix_path(" a /b "), " a /b ")
        self.assertEqual(normalize_relative_posix_path("dir name/f.txt"), "dir name/f.txt")

    def test_preserves_unicode_segments(self) -> None:
        self.assertEqual(normalize_relative_posix_path("café//naïve/./文件"), "café/naïve/文件")

    def test_is_idempotent(self) -> None:
        for path in ("a//b/./c/../d/", "./x", "a/..", "p/q/r/../../s"):
            with self.subTest(path=path):
                once = normalize_relative_posix_path(path)
                self.assertEqual(normalize_relative_posix_path(once), once)

    def test_is_deterministic(self) -> None:
        results = {normalize_relative_posix_path("a//b/../c/./d") for _ in range(50)}
        self.assertEqual(results, {"a/c/d"})

    def test_rejects_root_escapes(self) -> None:
        for path in ("..", "../", "../a", "a/../..", "a/b/../../../c", "./..", "a/../../b"):
            with self.subTest(path=path), self.assertRaisesRegex(
                PathNormalizationError, "escape"
            ):
                normalize_relative_posix_path(path)

    def test_rejects_escape_even_if_later_segments_return(self) -> None:
        with self.assertRaises(PathNormalizationError):
            normalize_relative_posix_path("../a/../a")

    def test_rejects_nul_bytes(self) -> None:
        for path in ("\x00", "a\x00b", "a/\x00", "a/b\x00/c", "../\x00"):
            with self.subTest(path=path), self.assertRaisesRegex(
                PathNormalizationError, "NUL"
            ):
                normalize_relative_posix_path(path)

    def test_rejects_absolute_paths(self) -> None:
        for path in ("/", "/a", "//a/b", "/./a", "/.."):
            with self.subTest(path=path), self.assertRaisesRegex(
                PathNormalizationError, "relative"
            ):
                normalize_relative_posix_path(path)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaisesRegex(PathNormalizationError, "non-empty"):
            normalize_relative_posix_path("")

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"a/b", ["a"], object()):
            with self.subTest(value=value), self.assertRaisesRegex(
                PathNormalizationError, "must be a string"
            ):
                normalize_relative_posix_path(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))
        with self.assertRaises(ValueError):
            normalize_relative_posix_path("../x")

    def test_error_message_includes_offending_path(self) -> None:
        with self.assertRaises(PathNormalizationError) as ctx:
            normalize_relative_posix_path("a/../../secret")
        self.assertIn("'a/../../secret'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

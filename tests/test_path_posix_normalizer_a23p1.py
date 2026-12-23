import unittest

from repo_ready.path_posix_normalizer_a23p1 import (
    PathNormalizationError,
    normalize_relative_posix_path,
)


class TestNormalizeRelativePosixPath(unittest.TestCase):
    def assert_normalizes(self, cases: dict[str, str]) -> None:
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(normalize_relative_posix_path(path), expected)

    def assert_rejected(self, paths: tuple[object, ...], message: str) -> None:
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathNormalizationError, message):
                    normalize_relative_posix_path(path)  # type: ignore[arg-type]

    def test_clean_paths_are_unchanged(self) -> None:
        self.assert_normalizes({"a": "a", "a/b/c.txt": "a/b/c.txt", ".env": ".env"})

    def test_collapses_duplicate_and_trailing_slashes(self) -> None:
        self.assert_normalizes({"a//b": "a/b", "a///b////c": "a/b/c", "a/b//": "a/b"})

    def test_drops_dot_segments(self) -> None:
        self.assert_normalizes({"./a": "a", "a/./b": "a/b", "a/b/.": "a/b", ".//./a": "a"})

    def test_resolves_parent_segments_inside_root(self) -> None:
        self.assert_normalizes(
            {"a/../b": "b", "a/b/../../c": "c", "a/b/..": "a", "a//./..//b": "b"}
        )

    def test_starting_directory_is_dot(self) -> None:
        self.assert_normalizes({".": ".", "./": ".", ".//.": ".", "a/..": "."})

    def test_keeps_names_that_are_not_special_in_posix(self) -> None:
        self.assert_normalizes(
            {
                "...": "...",
                "..a/b..": "..a/b..",
                "a\\..\\b": "a\\..\\b",
                "C:/a": "C:/a",
                "~/a": "~/a",
                " a / b ": " a / b ",
                "caf\u00e9/\u65e5": "caf\u00e9/\u65e5",
            }
        )

    def test_is_idempotent(self) -> None:
        for path in ("a//b/./c/../d/", "./", "a/.."):
            with self.subTest(path=path):
                once = normalize_relative_posix_path(path)
                self.assertEqual(normalize_relative_posix_path(once), once)

    def test_refuses_root_escapes(self) -> None:
        self.assert_rejected(
            ("..", "../a", "./..", "a/../..", "a/../../b", "../root/a", ".//../a"),
            "escapes",
        )

    def test_refuses_nul_bytes(self) -> None:
        self.assert_rejected(("\0", "a\0b", "a/\0", "a/\0/..", "/\0"), "NUL")

    def test_refuses_absolute_paths(self) -> None:
        self.assert_rejected(("/", "/a", "//a", "/../a"), "relative")

    def test_refuses_empty_path(self) -> None:
        self.assert_rejected(("",), "non-empty")

    def test_refuses_non_strings(self) -> None:
        self.assert_rejected((None, b"a", 1), "must be a string")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))


if __name__ == "__main__":
    unittest.main()

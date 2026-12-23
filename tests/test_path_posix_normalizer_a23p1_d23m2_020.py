import itertools
import posixpath
import unittest

from repo_ready.path_posix_normalizer_a23p1_d23m2_020 import (
    PathNormalizationError,
    normalize_path,
)


class TestNormalizePath(unittest.TestCase):
    def assert_normalizes(self, cases: dict[str, str]) -> None:
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_path(raw), expected)

    def assert_rejects(self, paths: tuple[str, ...], message: str) -> None:
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathNormalizationError, message):
                    normalize_path(path)

    def test_keeps_canonical_paths(self) -> None:
        self.assert_normalizes({"a": "a", "src/pkg/a.py": "src/pkg/a.py"})

    def test_collapses_duplicate_and_trailing_slashes(self) -> None:
        self.assert_normalizes({"a//b": "a/b", "a///b////c": "a/b/c", "a/b//": "a/b"})

    def test_drops_dot_segments(self) -> None:
        self.assert_normalizes({"./a": "a", "a/./b": "a/b", "a/b/.": "a/b"})

    def test_resolves_parent_segments_inside_root(self) -> None:
        self.assert_normalizes(
            {"a/../b": "b", "a/b/../../c": "c", "a//./b/..": "a", "a/../b/../c": "c"}
        )

    def test_starting_directory_becomes_dot(self) -> None:
        self.assert_normalizes(
            {".": ".", "./": ".", ".//.": ".", "a/..": ".", "a/b/../..": "."}
        )

    def test_preserves_names_that_only_resemble_special_segments(self) -> None:
        for path in ("...", "..a", "a..", ".git", "a\\..\\b", " a ", " ", "~", "C:"):
            with self.subTest(path=path):
                self.assertEqual(normalize_path(path), path)

    def test_rejects_root_escapes(self) -> None:
        self.assert_rejects(
            ("..", "../a", "./..", "a/../..", "a/../../b", "../a/..", ".//../a"),
            "escapes its root",
        )

    def test_rejects_absolute_paths(self) -> None:
        self.assert_rejects(("/", "/a", "//a", "/..", "/a/../b"), "must be relative")

    def test_rejects_nul_bytes(self) -> None:
        # The NUL is refused even when ".." would remove its segment.
        self.assert_rejects(("\0", "a\0b", "a/\0", "a\0/..", "/\0"), "NUL")

    def test_rejects_empty_string(self) -> None:
        self.assert_rejects(("",), "non-empty")

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"a/b", ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathNormalizationError, "must be a string"):
                    normalize_path(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))

    def test_agrees_with_posixpath_and_is_idempotent(self) -> None:
        segments = ("", ".", "..", "a", "b")
        for length in range(1, 5):
            for combo in itertools.product(segments, repeat=length):
                path = "/".join(combo)
                if not path or path.startswith("/"):
                    continue
                depths = itertools.accumulate(
                    {"": 0, ".": 0, "..": -1}.get(part, 1) for part in combo
                )
                with self.subTest(path=path):
                    if min(depths) < 0:
                        with self.assertRaises(PathNormalizationError):
                            normalize_path(path)
                    else:
                        result = normalize_path(path)
                        self.assertEqual(result, posixpath.normpath(path))
                        self.assertEqual(normalize_path(result), result)


if __name__ == "__main__":
    unittest.main()

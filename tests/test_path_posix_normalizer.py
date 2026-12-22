import itertools
import posixpath
import unittest

from repo_ready.path_posix_normalizer import (
    PathNormalizationError,
    normalize_posix_path,
)


class TestNormalizePosixPath(unittest.TestCase):
    def assert_normalizes(self, cases: dict[str, str]) -> None:
        for raw, expected in cases.items():
            with self.subTest(path=raw):
                self.assertEqual(normalize_posix_path(raw), expected)

    def assert_refused(self, paths: tuple[str, ...], message: str) -> None:
        for raw in paths:
            with self.subTest(path=raw):
                with self.assertRaisesRegex(PathNormalizationError, message):
                    normalize_posix_path(raw)

    def test_normalized_paths_are_unchanged(self) -> None:
        self.assert_normalizes(
            {path: path for path in ("a", "a/b/c.py", ".github/x", ".")}
        )

    def test_duplicate_and_trailing_slashes_are_collapsed(self) -> None:
        self.assert_normalizes(
            {"a//b": "a/b", "a///b////c": "a/b/c", "a/": "a", "a//": "a"}
        )

    def test_dot_segments_are_dropped(self) -> None:
        self.assert_normalizes(
            {"./a": "a", "a/./b": "a/b", "a/.": "a", "././.": ".", ".//a": "a"}
        )

    def test_parent_segments_resolve_inside_root(self) -> None:
        self.assert_normalizes(
            {
                "a/..": ".",
                "a/../b": "b",
                "a/b/../../c": "c",
                "a//./b/..//c/": "a/c",
                "./a/../.": ".",
            }
        )

    def test_other_characters_are_literal(self) -> None:
        names = ("...", "..a", "a..", "a\\..\\b", "..\\x", " ", " .. ", "~", "C:", "é")
        self.assert_normalizes({name: name for name in names})

    def test_root_escapes_are_refused(self) -> None:
        self.assert_refused(
            (
                "..",
                "../a",
                "./..",
                ".//../a",
                "a/../..",
                "a/../../b",
                "a/b/../../../c",
                "../a/b",
            ),
            "escape the root",
        )

    def test_absolute_paths_are_refused(self) -> None:
        self.assert_refused(("/", "/a", "//a/b", "/../a"), "must be relative")

    def test_nul_bytes_are_refused(self) -> None:
        self.assert_refused(
            ("\0", "a\0", "a/\0/b", "a\0/..", "../\0", "/\0"), "NUL bytes"
        )

    def test_empty_string_is_refused(self) -> None:
        self.assert_refused(("",), "non-empty")

    def test_non_strings_are_refused(self) -> None:
        for value in (None, b"a/b", 1, ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathNormalizationError, "must be a string"):
                    normalize_posix_path(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))

    def test_exhaustive_short_paths_match_posixpath(self) -> None:
        segments = ("", ".", "..", "a", "b")
        for length in range(1, 6):
            for parts in itertools.product(segments, repeat=length):
                raw = "/".join(parts)
                if not raw or raw.startswith("/"):
                    continue
                depths = itertools.accumulate(
                    {"": 0, ".": 0, "..": -1}.get(part, 1) for part in parts
                )
                with self.subTest(path=raw):
                    if min(depths) < 0:
                        with self.assertRaises(PathNormalizationError):
                            normalize_posix_path(raw)
                    else:
                        result = normalize_posix_path(raw)
                        self.assertEqual(result, posixpath.normpath(raw))
                        self.assertEqual(normalize_posix_path(result), result)


if __name__ == "__main__":
    unittest.main()

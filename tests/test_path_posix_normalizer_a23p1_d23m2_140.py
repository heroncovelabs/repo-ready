import unittest

from repo_ready.path_posix_normalizer_a23p1_d23m2_140 import (
    PathNormalizationError,
    normalize_many,
    normalize_relative_posix,
)


class TestNormalize(unittest.TestCase):
    def test_happy(self) -> None:
        cases = {
            "a/b": "a/b",
            "a//b///c": "a/b/c",
            "./a/./b/": "a/b",
            "a/b/../c": "a/c",
            "a/..": ".",
            "": ".",
            ".": ".",
            "./": ".",
            "a/../b/..": ".",
            "...": "...",
            "a/.../b": "a/.../b",
            ".hidden/x": ".hidden/x",
        }
        for src, want in cases.items():
            self.assertEqual(normalize_relative_posix(src), want, src)

    def test_idempotent(self) -> None:
        once = normalize_relative_posix("a//b/./c/../d")
        self.assertEqual(normalize_relative_posix(once), once)

    def test_escape(self) -> None:
        for bad in ["..", "../a", "a/../..", "a/../../b", "./.."]:
            with self.assertRaises(PathNormalizationError, msg=bad):
                normalize_relative_posix(bad)

    def test_absolute(self) -> None:
        for bad in ["/", "/a", "//a"]:
            with self.assertRaises(PathNormalizationError, msg=bad):
                normalize_relative_posix(bad)

    def test_nul(self) -> None:
        for bad in ["\x00", "a\x00b", "a/b\x00"]:
            with self.assertRaises(PathNormalizationError, msg=bad):
                normalize_relative_posix(bad)

    def test_non_str(self) -> None:
        for bad in [None, 1, b"a"]:
            with self.assertRaises(PathNormalizationError):
                normalize_relative_posix(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathNormalizationError, ValueError))

    def test_many(self) -> None:
        self.assertEqual(normalize_many(["a//b", "./c"]), ["a/b", "c"])
        self.assertEqual(normalize_many([]), [])
        with self.assertRaises(PathNormalizationError):
            normalize_many(["a", ".."])


if __name__ == "__main__":
    unittest.main()

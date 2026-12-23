import unittest

from repo_ready.path_sandbox_resolver_c23p1 import (
    SandboxPathError,
    normalize_relative,
    normalize_root,
    resolve_in_root,
)


class TestNormalizeRelative(unittest.TestCase):
    def test_plain_paths_are_unchanged(self) -> None:
        self.assertEqual(normalize_relative("a"), "a")
        self.assertEqual(normalize_relative("a/b/c.txt"), "a/b/c.txt")

    def test_collapses_dots_and_repeated_slashes(self) -> None:
        self.assertEqual(normalize_relative("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_relative("a/b/../c"), "a/c")
        self.assertEqual(normalize_relative("a/b/c/../../d"), "a/d")

    def test_root_spellings_become_empty(self) -> None:
        for root in ("", ".", "./", "./.", "a/..", "a/b/../.."):
            with self.subTest(root=root):
                self.assertEqual(normalize_relative(root), "")

    def test_dot_prefixed_names_are_ordinary_segments(self) -> None:
        self.assertEqual(normalize_relative(".hidden/...x/..."), ".hidden/...x/...")
        self.assertEqual(normalize_relative("..a/b.."), "..a/b..")

    def test_backslash_and_spaces_are_literal_characters(self) -> None:
        self.assertEqual(normalize_relative("a\\..\\b"), "a\\..\\b")
        self.assertEqual(normalize_relative(" a / b "), " a / b ")

    def test_rejects_parent_escapes(self) -> None:
        for bad in ("..", "../x", "a/../..", "a/../../a", "./..", "a/b/../../../c"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                normalize_relative(bad)

    def test_rejects_leading_slash(self) -> None:
        for bad in ("/", "/etc/passwd", "//a", "/./a"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                normalize_relative(bad)

    def test_rejects_null_bytes(self) -> None:
        for bad in ("\x00", "a\x00b", "a/\x00", "a/b\x00/../c"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                normalize_relative(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"a/b", 3, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                normalize_relative(bad)  # type: ignore[arg-type]

    def test_error_is_value_error_with_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "escapes the virtual root"):
            normalize_relative("../x")
        with self.assertRaisesRegex(SandboxPathError, "null byte"):
            normalize_relative("a\x00")
        with self.assertRaisesRegex(SandboxPathError, "must be relative"):
            normalize_relative("/a")


class TestNormalizeRoot(unittest.TestCase):
    def test_normalizes_absolute_roots(self) -> None:
        self.assertEqual(normalize_root("/srv/data"), "/srv/data")
        self.assertEqual(normalize_root("/srv//data/./"), "/srv/data")
        self.assertEqual(normalize_root("//srv"), "/srv")

    def test_filesystem_root_spellings(self) -> None:
        for root in ("/", "//", "/.", "/./"):
            with self.subTest(root=root):
                self.assertEqual(normalize_root(root), "/")

    def test_rejects_invalid_roots(self) -> None:
        for bad in ("", "srv", "./srv", "/srv/../etc", "/..", "/srv\x00"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                normalize_root(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SandboxPathError):
            normalize_root(None)  # type: ignore[arg-type]


class TestResolveInRoot(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(resolve_in_root("/srv/data", "a.txt"), "/srv/data/a.txt")
        self.assertEqual(
            resolve_in_root("/srv/data", "a/./b/../c.txt"), "/srv/data/a/c.txt"
        )
        self.assertEqual(resolve_in_root("/srv/data/", "x//y/"), "/srv/data/x/y")

    def test_empty_relative_path_returns_root(self) -> None:
        for path in ("", ".", "a/.."):
            with self.subTest(path=path):
                self.assertEqual(resolve_in_root("/srv/data/", path), "/srv/data")

    def test_filesystem_root(self) -> None:
        self.assertEqual(resolve_in_root("/", "a/b"), "/a/b")
        self.assertEqual(resolve_in_root("/", ""), "/")

    def test_result_stays_under_root(self) -> None:
        root = "/sandbox"
        for path in ("a", "a/b/../c", "./x/./y", "p/q/../../r"):
            with self.subTest(path=path):
                self.assertTrue(resolve_in_root(root, path).startswith(root + "/"))

    def test_rejects_bad_paths(self) -> None:
        for bad in ("../etc", "/etc/passwd", "a\x00b", "a/../../b"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                resolve_in_root("/srv/data", bad)

    def test_rejects_bad_roots(self) -> None:
        for bad in ("relative", "", "/a/../b"):
            with self.subTest(bad=bad), self.assertRaises(SandboxPathError):
                resolve_in_root(bad, "a")

    def test_is_deterministic(self) -> None:
        results = {resolve_in_root("/r", "a/./b/../c") for _ in range(5)}
        self.assertEqual(results, {"/r/a/c"})


if __name__ == "__main__":
    unittest.main()

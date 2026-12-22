import unittest

from repo_ready.path_sandbox_resolver import (
    PathEscapeError,
    SandboxPathError,
    normalize_relative_path,
    resolve_in_root,
)


class TestNormalizeRelativePath(unittest.TestCase):
    def test_plain_relative_paths_are_unchanged(self) -> None:
        self.assertEqual(normalize_relative_path("a"), "a")
        self.assertEqual(normalize_relative_path("a/b/c.txt"), "a/b/c.txt")

    def test_collapses_empty_and_current_directory_segments(self) -> None:
        self.assertEqual(normalize_relative_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_relative_path("a///b"), "a/b")

    def test_parent_segments_cancel_the_previous_segment(self) -> None:
        self.assertEqual(normalize_relative_path("a/b/../c"), "a/c")
        self.assertEqual(normalize_relative_path("a/../b"), "b")
        self.assertEqual(normalize_relative_path("a/b/../../c"), "c")

    def test_parent_segment_may_return_to_the_root(self) -> None:
        self.assertEqual(normalize_relative_path("a/.."), "")

    def test_root_spellings_normalize_to_empty_string(self) -> None:
        for spelling in (".", "./", "./.", "a/.."):
            with self.subTest(spelling=spelling):
                self.assertEqual(normalize_relative_path(spelling), "")

    def test_dots_inside_a_name_are_ordinary_characters(self) -> None:
        self.assertEqual(normalize_relative_path("..a/b..c"), "..a/b..c")
        self.assertEqual(normalize_relative_path(".hidden/.env"), ".hidden/.env")

    def test_backslashes_are_ordinary_characters_on_posix(self) -> None:
        self.assertEqual(normalize_relative_path("a\\b"), "a\\b")

    def test_is_deterministic(self) -> None:
        first = normalize_relative_path("x/./y/../z")
        second = normalize_relative_path("x/./y/../z")
        self.assertEqual(first, second)
        self.assertEqual(first, "x/z")

    def test_rejects_leading_parent_segment(self) -> None:
        with self.assertRaises(PathEscapeError):
            normalize_relative_path("..")
        with self.assertRaises(PathEscapeError):
            normalize_relative_path("../a")

    def test_rejects_escape_after_descending(self) -> None:
        with self.assertRaises(PathEscapeError):
            normalize_relative_path("a/../../b")
        with self.assertRaises(PathEscapeError):
            normalize_relative_path("./a/../../../b")

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(SandboxPathError):
            normalize_relative_path("")

    def test_rejects_leading_slash(self) -> None:
        for path in ("/", "/etc/passwd", "//a", "/a/../b"):
            with self.subTest(path=path):
                with self.assertRaises(SandboxPathError):
                    normalize_relative_path(path)

    def test_rejects_null_byte(self) -> None:
        for path in ("a\x00b", "\x00", "ok/\x00../x", "a/b\x00"):
            with self.subTest(path=path):
                with self.assertRaises(SandboxPathError):
                    normalize_relative_path(path)

    def test_null_byte_is_rejected_before_escape_check(self) -> None:
        with self.assertRaises(SandboxPathError) as ctx:
            normalize_relative_path("../\x00")
        self.assertNotIsInstance(ctx.exception, PathEscapeError)

    def test_rejects_non_string_input(self) -> None:
        for value in (None, 1, b"a/b", ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_relative_path(value)  # type: ignore[arg-type]

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            normalize_relative_path("../x")
        with self.assertRaises(ValueError):
            normalize_relative_path("")

    def test_path_escape_error_is_a_sandbox_error(self) -> None:
        self.assertTrue(issubclass(PathEscapeError, SandboxPathError))


class TestResolveInRoot(unittest.TestCase):
    def test_joins_relative_path_onto_root(self) -> None:
        self.assertEqual(resolve_in_root("a/b.txt", "/work"), "/work/a/b.txt")

    def test_default_root_is_slash(self) -> None:
        self.assertEqual(resolve_in_root("a/b"), "/a/b")

    def test_root_slash_is_not_doubled(self) -> None:
        self.assertEqual(resolve_in_root("a", "/"), "/a")
        self.assertEqual(resolve_in_root("a", "//"), "/a")

    def test_dot_resolves_to_root(self) -> None:
        self.assertEqual(resolve_in_root(".", "/work"), "/work")
        self.assertEqual(resolve_in_root("a/..", "/work"), "/work")
        self.assertEqual(resolve_in_root(".", "/"), "/")

    def test_normalizes_root(self) -> None:
        self.assertEqual(resolve_in_root("a", "/work/"), "/work/a")
        self.assertEqual(resolve_in_root("a", "/./work//sub"), "/work/sub/a")

    def test_normalizes_relative_part(self) -> None:
        self.assertEqual(resolve_in_root("./x//y/../z", "/w"), "/w/x/z")

    def test_is_deterministic(self) -> None:
        self.assertEqual(
            resolve_in_root("a/../b", "/root"),
            resolve_in_root("a/../b", "/root"),
        )

    def test_result_stays_under_root(self) -> None:
        resolved = resolve_in_root("deep/er/file", "/sandbox")
        self.assertTrue(resolved.startswith("/sandbox/"))

    def test_rejects_escape(self) -> None:
        with self.assertRaises(PathEscapeError):
            resolve_in_root("../etc/passwd", "/work")
        with self.assertRaises(PathEscapeError):
            resolve_in_root("a/../../x", "/work")

    def test_rejects_absolute_relative_path(self) -> None:
        with self.assertRaises(SandboxPathError):
            resolve_in_root("/etc/passwd", "/work")

    def test_rejects_null_byte(self) -> None:
        with self.assertRaises(SandboxPathError):
            resolve_in_root("a\x00", "/work")

    def test_rejects_empty_relative_path(self) -> None:
        with self.assertRaises(SandboxPathError):
            resolve_in_root("", "/work")

    def test_rejects_relative_root(self) -> None:
        for root in ("work", "", "./work"):
            with self.subTest(root=root):
                with self.assertRaises(SandboxPathError):
                    resolve_in_root("a", root)

    def test_rejects_parent_segment_in_root(self) -> None:
        with self.assertRaises(SandboxPathError):
            resolve_in_root("a", "/work/../etc")

    def test_rejects_null_byte_in_root(self) -> None:
        with self.assertRaises(SandboxPathError):
            resolve_in_root("a", "/wo\x00rk")

    def test_rejects_non_string_arguments(self) -> None:
        with self.assertRaises(TypeError):
            resolve_in_root(None, "/work")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_in_root("a", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.path_sandbox_resolver_a23p1 import (
    PathSandboxError,
    is_safe,
    normalize_relative,
    resolve_in_root,
)


class TestResolve(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(resolve_in_root("/srv", "a/b.txt"), "/srv/a/b.txt")

    def test_dots_and_slashes_collapse(self) -> None:
        self.assertEqual(resolve_in_root("/srv/", "./a//b/"), "/srv/a/b")

    def test_inner_dotdot_allowed(self) -> None:
        self.assertEqual(resolve_in_root("/srv", "a/../b"), "/srv/b")

    def test_resolves_to_root(self) -> None:
        self.assertEqual(resolve_in_root("/srv", "."), "/srv")
        self.assertEqual(resolve_in_root("/srv", "a/.."), "/srv")
        self.assertEqual(resolve_in_root("/", "a"), "/a")
        self.assertEqual(resolve_in_root("/", "."), "/")

    def test_escape_refused(self) -> None:
        for p in ("..", "../x", "a/../../x", "a/b/../../.."):
            with self.assertRaises(PathSandboxError, msg=p):
                resolve_in_root("/srv", p)

    def test_dotdot_lookalikes_ok(self) -> None:
        self.assertEqual(resolve_in_root("/srv", "..a/b.."), "/srv/..a/b..")

    def test_leading_slash_refused(self) -> None:
        for p in ("/etc/passwd", "//x"):
            with self.assertRaises(PathSandboxError):
                resolve_in_root("/srv", p)

    def test_null_byte_refused(self) -> None:
        with self.assertRaises(PathSandboxError):
            resolve_in_root("/srv", "a\x00b")
        with self.assertRaises(PathSandboxError):
            resolve_in_root("/s\x00rv", "a")

    def test_empty_and_nonstring(self) -> None:
        with self.assertRaises(PathSandboxError):
            resolve_in_root("/srv", "")
        with self.assertRaises(PathSandboxError):
            resolve_in_root("/srv", None)  # type: ignore[arg-type]
        with self.assertRaises(PathSandboxError):
            resolve_in_root(None, "a")  # type: ignore[arg-type]

    def test_bad_root(self) -> None:
        with self.assertRaises(PathSandboxError):
            resolve_in_root("srv", "a")
        with self.assertRaises(PathSandboxError):
            resolve_in_root("/srv/../etc", "a")

    def test_normalize_and_is_safe(self) -> None:
        self.assertEqual(normalize_relative("a/./b/../c"), ("a", "c"))
        self.assertEqual(normalize_relative("."), ())
        self.assertTrue(is_safe("/srv", "a"))
        self.assertFalse(is_safe("/srv", "../a"))
        self.assertFalse(is_safe("/srv", "/a"))

    def test_deterministic(self) -> None:
        self.assertEqual(resolve_in_root("/r", "x/y"), resolve_in_root("/r", "x/y"))


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.path_sandbox_resolver_n23p1 import (
    SandboxError,
    normalize_relative,
    normalize_root,
    resolve_in_root,
)


class TestNormalizeRelative(unittest.TestCase):
    def test_plain_paths_are_unchanged(self) -> None:
        self.assertEqual(normalize_relative("a"), "a")
        self.assertEqual(normalize_relative("src/pkg/mod.py"), "src/pkg/mod.py")

    def test_drops_dot_and_empty_components(self) -> None:
        self.assertEqual(normalize_relative("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_relative("a/./b/."), "a/b")

    def test_root_spellings_become_dot(self) -> None:
        for root in (".", "./", "./.", "a/..", "a/b/../.."):
            with self.subTest(root=root):
                self.assertEqual(normalize_relative(root), ".")

    def test_parent_inside_root_is_resolved(self) -> None:
        self.assertEqual(normalize_relative("a/../b"), "b")
        self.assertEqual(normalize_relative("a/b/../c/../d"), "a/d")
        self.assertEqual(normalize_relative("a/../b/../c"), "c")

    def test_backslashes_and_spaces_are_literal(self) -> None:
        self.assertEqual(normalize_relative("a\\b"), "a\\b")
        self.assertEqual(normalize_relative(" a b "), " a b ")

    def test_dotfiles_are_not_parents(self) -> None:
        self.assertEqual(normalize_relative(".hidden/..x"), ".hidden/..x")
        self.assertEqual(normalize_relative("..."), "...")

    def test_refuses_escape_above_root(self) -> None:
        for bad in ("..", "../x", "a/../../x", "a/b/../../../x", "./../x"):
            with self.subTest(bad=bad), self.assertRaises(SandboxError):
                normalize_relative(bad)

    def test_refuses_leading_slash(self) -> None:
        for bad in ("/", "/etc/passwd", "//x", "/./a"):
            with self.subTest(bad=bad), self.assertRaises(SandboxError):
                normalize_relative(bad)

    def test_refuses_null_bytes(self) -> None:
        for bad in ("a\x00b", "\x00", "a/\x00", "a/b\x00/../c"):
            with self.subTest(bad=repr(bad)), self.assertRaises(SandboxError):
                normalize_relative(bad)

    def test_refuses_empty_string(self) -> None:
        with self.assertRaises(SandboxError):
            normalize_relative("")

    def test_refuses_non_string(self) -> None:
        for bad in (None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(SandboxError):
                normalize_relative(bad)  # type: ignore[arg-type]

    def test_sandbox_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_relative("..")


class TestNormalizeRoot(unittest.TestCase):
    def test_canonical_roots(self) -> None:
        self.assertEqual(normalize_root("/srv/app"), "/srv/app")
        self.assertEqual(normalize_root("/srv//app/./"), "/srv/app")
        self.assertEqual(normalize_root("/"), "/")
        self.assertEqual(normalize_root("//"), "/")

    def test_refuses_invalid_roots(self) -> None:
        for bad in ("", "srv/app", "/srv/../etc", "/a\x00b", "../x"):
            with self.subTest(bad=repr(bad)), self.assertRaises(SandboxError):
                normalize_root(bad)

    def test_refuses_non_string_root(self) -> None:
        with self.assertRaises(SandboxError):
            normalize_root(None)  # type: ignore[arg-type]


class TestResolveInRoot(unittest.TestCase):
    def test_joins_under_root(self) -> None:
        self.assertEqual(resolve_in_root("/srv/app", "src/a.py"), "/srv/app/src/a.py")
        self.assertEqual(resolve_in_root("/srv/app/", "./docs//x.md"), "/srv/app/docs/x.md")

    def test_dot_is_the_root(self) -> None:
        self.assertEqual(resolve_in_root("/srv/app", "."), "/srv/app")
        self.assertEqual(resolve_in_root("/srv/app", "a/.."), "/srv/app")

    def test_inner_parent_stays_inside(self) -> None:
        self.assertEqual(resolve_in_root("/srv/app", "src/../docs/x.md"), "/srv/app/docs/x.md")

    def test_filesystem_root(self) -> None:
        self.assertEqual(resolve_in_root("/", "etc/hosts"), "/etc/hosts")
        self.assertEqual(resolve_in_root("/", "."), "/")

    def test_escape_is_refused(self) -> None:
        with self.assertRaises(SandboxError):
            resolve_in_root("/srv/app", "../secret")
        with self.assertRaises(SandboxError):
            resolve_in_root("/srv/app", "src/../../secret")

    def test_leading_slash_and_null_refused(self) -> None:
        with self.assertRaises(SandboxError):
            resolve_in_root("/srv/app", "/etc/passwd")
        with self.assertRaises(SandboxError):
            resolve_in_root("/srv/app", "a\x00b")

    def test_invalid_root_refused_before_path(self) -> None:
        with self.assertRaises(SandboxError):
            resolve_in_root("relative", "a")
        with self.assertRaises(SandboxError):
            resolve_in_root("/srv/app", "")


if __name__ == "__main__":
    unittest.main()

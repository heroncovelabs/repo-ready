import unittest

from repo_ready.pyproject_dependency_lister_m23p1 import (
    DependencyParseError,
    Requirement,
    list_dependencies,
    normalize_name,
    parse_requirement,
)


class TestParse(unittest.TestCase):
    def test_bare_name(self) -> None:
        self.assertEqual(parse_requirement("requests"), Requirement(name="requests"))

    def test_normalization(self) -> None:
        self.assertEqual(parse_requirement("Foo_Bar.baz").name, "foo-bar-baz")
        self.assertEqual(normalize_name("A__b"), "a-b")

    def test_specifiers_sorted(self) -> None:
        r = parse_requirement("pkg >= 1.0, < 2")
        self.assertEqual(r.specifiers, ("<2", ">=1.0"))

    def test_parenthesized_specifiers(self) -> None:
        self.assertEqual(parse_requirement("pkg (>=1.0)").specifiers, (">=1.0",))

    def test_extras(self) -> None:
        r = parse_requirement("pkg[Security, socks,security]==1.*")
        self.assertEqual(r.extras, ("security", "socks"))
        self.assertEqual(r.specifiers, ("==1.*",))

    def test_empty_extras(self) -> None:
        self.assertEqual(parse_requirement("pkg[]").extras, ())

    def test_marker(self) -> None:
        r = parse_requirement("pkg>=1; python_version < '3.12'  and os_name=='nt'")
        self.assertEqual(r.marker, "python_version < '3.12' and os_name=='nt'")

    def test_marker_preserves_string_spaces(self) -> None:
        r = parse_requirement("pkg; platform_system == 'a  b'")
        self.assertEqual(r.marker, "platform_system == 'a  b'")

    def test_marker_complex(self) -> None:
        r = parse_requirement(
            "pkg; (os_name == 'nt' or sys_platform not in 'linux') and extra == 'x'"
        )
        self.assertIsNotNone(r.marker)

    def test_url(self) -> None:
        r = parse_requirement("pkg @ https://example.com/p.whl ; os_name=='nt'")
        self.assertEqual(r.url, "https://example.com/p.whl")
        self.assertEqual(r.marker, "os_name=='nt'")
        self.assertEqual(r.specifiers, ())

    def test_url_no_marker(self) -> None:
        self.assertIsNone(parse_requirement("pkg@file:///a/b").marker)


class TestErrors(unittest.TestCase):
    def test_invalid(self) -> None:
        bad = [
            "",
            "   ",
            "-pkg",
            "pkg[",
            "pkg[a,,b]",
            "pkg[bad name]",
            "pkg>=",
            "pkg>=1,",
            "pkg ()",
            "pkg 1.0",
            "pkg=>1",
            "pkg @",
            "pkg @ not a url",
            "pkg @ nourl",
            "pkg;",
            "pkg; foo == 'x'",
            "pkg; os_name ==",
            "pkg; os_name == 'x' and",
            "pkg; (os_name == 'x'",
            "pkg; os_name == 'x')",
            "pkg; os_name 'x'",
            "pkg; os_name not 'x'",
            "pkg; os_name == 'x' extra",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(DependencyParseError):
                    parse_requirement(text)

    def test_non_string(self) -> None:
        with self.assertRaises(DependencyParseError):
            parse_requirement(None)  # type: ignore[arg-type]
        with self.assertRaises(DependencyParseError):
            normalize_name("")

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(DependencyParseError, ValueError))


class TestList(unittest.TestCase):
    def test_sorted_deduplicated(self) -> None:
        out = list_dependencies(["b>=1", "A", "a", "b >= 1"])
        self.assertEqual([r.name for r in out], ["a", "b"])
        self.assertEqual(len(out), 2)

    def test_deterministic(self) -> None:
        a = list_dependencies(["x[b]", "x", "x[a]"])
        b = list_dependencies(["x", "x[a]", "x[b]"])
        self.assertEqual(a, b)

    def test_rejects_bare_string_and_bad_item(self) -> None:
        with self.assertRaises(DependencyParseError):
            list_dependencies("requests")
        with self.assertRaises(DependencyParseError):
            list_dependencies(["ok", "!!"])


if __name__ == "__main__":
    unittest.main()

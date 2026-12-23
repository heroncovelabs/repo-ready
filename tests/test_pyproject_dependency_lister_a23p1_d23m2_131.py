import unittest

from repo_ready.pyproject_dependency_lister_a23p1_d23m2_131 import (
    InvalidRequirementError,
    list_dependencies,
    parse_requirement,
)


class TestParse(unittest.TestCase):
    def test_bare_name(self) -> None:
        r = parse_requirement("  Foo_Bar.baz ")
        self.assertEqual(r.name, "foo-bar-baz")
        self.assertEqual(r.extras, ())
        self.assertEqual(r.specifiers, ())
        self.assertIsNone(r.marker)

    def test_specifiers(self) -> None:
        r = parse_requirement("requests >= 2.0, <3, !=2.5")
        self.assertEqual(r.specifiers, ("!=2.5", "<3", ">=2.0"))

    def test_parenthesized(self) -> None:
        self.assertEqual(parse_requirement("a (==1.0)").specifiers, ("==1.0",))

    def test_extras(self) -> None:
        r = parse_requirement("pkg[Security, Socks_x,security]>=1")
        self.assertEqual(r.extras, ("security", "socks-x"))
        self.assertEqual(parse_requirement("pkg[]").extras, ())

    def test_marker(self) -> None:
        r = parse_requirement("pkg>=1; python_version<'3.9' and (os_name=='nt' or extra == \"x\")")
        self.assertEqual(
            r.marker, "python_version < '3.9' and ( os_name == 'nt' or extra == \"x\" )"
        )

    def test_not_in_marker(self) -> None:
        r = parse_requirement("pkg; 'a' not in platform_version")
        self.assertEqual(r.marker, "'a' not in platform_version")

    def test_url(self) -> None:
        r = parse_requirement("pkg @ https://x.org/p.whl ; os_name == 'nt'")
        self.assertEqual(r.url, "https://x.org/p.whl")
        self.assertEqual(r.marker, "os_name == 'nt'")
        self.assertEqual(r.specifiers, ())

    def test_list_sorted_deterministic(self) -> None:
        out = list_dependencies(["zed", "Alpha>=1", "alpha<1"])
        self.assertEqual([(r.name, r.specifiers) for r in out],
                         [("alpha", ("<1",)), ("alpha", (">=1",)), ("zed", ())])

    def test_errors(self) -> None:
        bad = [
            "", "   ", "-bad", "pkg[", "pkg[a,,b]", "pkg[a b]", "pkg>=", "pkg 1.0",
            "pkg>=1,,<2", "pkg>=1,", "pkg;", "pkg; foo == 'x'", "pkg; os_name ==",
            "pkg; (os_name == 'nt'", "pkg; os_name == 'nt')", "pkg; os_name == 'a' and",
            "pkg @ nourl", "pkg @", "pkg; os_name = 'x'", "pkg; os_name == 'x' extra",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(InvalidRequirementError):
                    parse_requirement(text)

    def test_non_string(self) -> None:
        with self.assertRaises(InvalidRequirementError):
            parse_requirement(None)  # type: ignore[arg-type]

    def test_list_propagates_error(self) -> None:
        with self.assertRaises(ValueError):
            list_dependencies(["ok", ""])


if __name__ == "__main__":
    unittest.main()

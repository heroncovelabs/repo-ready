import unittest

from repo_ready.pyproject_dependency_lister_a23p1 import (
    InvalidRequirementError,
    Requirement,
    normalize_name,
    parse_requirement,
    parse_requirements,
)


class TestParse(unittest.TestCase):
    def test_bare_name(self) -> None:
        self.assertEqual(parse_requirement("requests"), Requirement(name="requests"))

    def test_name_normalized(self) -> None:
        self.assertEqual(parse_requirement("Foo_Bar.baz").name, "foo-bar-baz")
        self.assertEqual(normalize_name("A__b"), "a-b")

    def test_specifiers_sorted_deduped(self) -> None:
        r = parse_requirement("pkg >= 1.0, <2, !=1.5.*, <2")
        self.assertEqual(r.specifiers, ("!=1.5.*", "<2", ">=1.0"))

    def test_parenthesised_specifiers(self) -> None:
        self.assertEqual(parse_requirement("pkg (>=1.0)").specifiers, (">=1.0",))

    def test_extras_sorted_normalized(self) -> None:
        r = parse_requirement("pkg[Security, socks,security]>=1")
        self.assertEqual(r.extras, ("security", "socks"))
        self.assertEqual(r.specifiers, (">=1",))

    def test_empty_extras(self) -> None:
        self.assertEqual(parse_requirement("pkg[]").extras, ())

    def test_marker(self) -> None:
        r = parse_requirement("pkg>=1 ;  python_version<'3.9'  and  (os_name == \"nt\" or extra == 'x')")
        self.assertEqual(r.marker, "python_version<'3.9' and (os_name == \"nt\" or extra == 'x')")

    def test_marker_not_in(self) -> None:
        r = parse_requirement("pkg; 'a' not in platform_version")
        self.assertEqual(r.marker, "'a' not in platform_version")

    def test_url(self) -> None:
        r = parse_requirement("pkg[a] @ https://x.org/p.whl ; python_version>'3'")
        self.assertEqual(r.url, "https://x.org/p.whl")
        self.assertEqual(r.marker, "python_version>'3'")
        self.assertEqual(r.specifiers, ())

    def test_url_without_marker(self) -> None:
        self.assertEqual(parse_requirement("pkg @ file:///tmp/p").url, "file:///tmp/p")

    def test_wildcard_equal(self) -> None:
        self.assertEqual(parse_requirement("pkg==1.*").specifiers, ("==1.*",))

    def test_deterministic_and_list(self) -> None:
        items = ["b>=1", "A"]
        self.assertEqual(parse_requirements(items), parse_requirements(items))
        self.assertEqual([r.name for r in parse_requirements(items)], ["b", "a"])


class TestErrors(unittest.TestCase):
    def test_invalid(self) -> None:
        bad = [
            "",
            "   ",
            "-pkg",
            "pkg-",
            "pkg[a",
            "pkg[a,,b]",
            "pkg[a b]",
            "pkg>=",
            "pkg>1,",
            "pkg 1.0",
            "pkg=1",
            "pkg>=1.*",
            "pkg==1.*.2",
            "pkg (>=1",
            "pkg ()",
            "pkg;",
            "pkg; foo == '1'",
            "pkg; python_version <",
            "pkg; (python_version < '3'",
            "pkg; python_version < '3' and",
            "pkg; python_version < '3' extra",
            "pkg; 'a' not 'b'",
            "pkg @",
            "pkg @ not a url",
            "pkg @ nourl",
            "pkg; python_version < '3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(InvalidRequirementError):
                    parse_requirement(text)

    def test_non_string(self) -> None:
        with self.assertRaises(InvalidRequirementError):
            parse_requirement(None)  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(InvalidRequirementError, ValueError))

    def test_batch_propagates(self) -> None:
        with self.assertRaises(InvalidRequirementError):
            parse_requirements(["ok", ""])


if __name__ == "__main__":
    unittest.main()

import tomllib
import unittest

from repo_ready.pyproject_dependency_lister_s23p1 import (
    InvalidRequirementError,
    PyprojectDependencies,
    Requirement,
    list_dependencies,
    list_pyproject_dependencies,
    normalize_name,
    parse_requirement,
)


class TestNormalizeName(unittest.TestCase):
    def test_collapses_separator_runs_and_lowercases(self) -> None:
        self.assertEqual(normalize_name("Foo.Bar__baz--QUX"), "foo-bar-baz-qux")

    def test_single_character_name(self) -> None:
        self.assertEqual(normalize_name("A"), "a")

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "-foo", "foo-", "foo bar", "foo!"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                normalize_name(name)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(42)  # type: ignore[arg-type]


class TestParseRequirementHappyPaths(unittest.TestCase):
    def test_bare_name(self) -> None:
        req = parse_requirement("requests")
        self.assertEqual(
            req,
            Requirement(name="requests", normalized_name="requests"),
        )
        self.assertEqual(req.specifier, "")
        self.assertEqual(str(req), "requests")

    def test_full_requirement(self) -> None:
        req = parse_requirement(
            'Requests[Security, socks] >= 2.8.1, < 3 ; python_version < "3.12"'
        )
        self.assertEqual(req.name, "Requests")
        self.assertEqual(req.normalized_name, "requests")
        self.assertEqual(req.extras, ("security", "socks"))
        self.assertEqual(req.specifiers, (("<", "3"), (">=", "2.8.1")))
        self.assertIsNone(req.url)
        self.assertEqual(req.marker, 'python_version < "3.12"')
        self.assertEqual(
            str(req), 'requests[security,socks]<3,>=2.8.1; python_version < "3.12"'
        )

    def test_name_is_normalized(self) -> None:
        self.assertEqual(parse_requirement("Zope.Interface").normalized_name, "zope-interface")

    def test_extras_are_normalized_deduplicated_and_sorted(self) -> None:
        req = parse_requirement("pkg[Test_Extra, docs, test-extra, DOCS]")
        self.assertEqual(req.extras, ("docs", "test-extra"))

    def test_empty_extras(self) -> None:
        self.assertEqual(parse_requirement("pkg[ ]").extras, ())

    def test_all_version_operators(self) -> None:
        for operator in ("===", "==", "!=", "~=", "<=", ">=", "<", ">"):
            with self.subTest(operator=operator):
                req = parse_requirement(f"pkg{operator}1.0")
                self.assertEqual(req.specifiers, ((operator, "1.0"),))

    def test_parenthesized_specifiers(self) -> None:
        req = parse_requirement("pkg ( >=1.0 , <2.0 )")
        self.assertEqual(req.specifiers, (("<", "2.0"), (">=", "1.0")))

    def test_specifier_order_and_duplicates_do_not_matter(self) -> None:
        first = parse_requirement("pkg>=1,<2")
        second = parse_requirement("pkg <2, >=1, <2")
        self.assertEqual(first, second)
        self.assertEqual(first.specifier, "<2,>=1")

    def test_wildcard_versions(self) -> None:
        self.assertEqual(parse_requirement("pkg==1.*").specifiers, (("==", "1.*"),))
        self.assertEqual(parse_requirement("pkg!=1.2.*").specifiers, (("!=", "1.2.*"),))

    def test_complex_version_forms(self) -> None:
        req = parse_requirement("pkg==1!2.0rc1.post3.dev4+local.7")
        self.assertEqual(req.specifiers, (("==", "1!2.0rc1.post3.dev4+local.7"),))

    def test_arbitrary_equality_accepts_any_token(self) -> None:
        self.assertEqual(parse_requirement("pkg===foo@bar").specifiers, (("===", "foo@bar"),))

    def test_direct_url_reference(self) -> None:
        req = parse_requirement("Pip @ https://example.com/pip-1.0.zip")
        self.assertEqual(req.url, "https://example.com/pip-1.0.zip")
        self.assertEqual(req.specifiers, ())
        self.assertEqual(str(req), "pip @ https://example.com/pip-1.0.zip")

    def test_direct_url_with_extras_and_marker(self) -> None:
        req = parse_requirement(
            "pkg[cli]@ file:///tmp/pkg.whl ; sys_platform=='linux'"
        )
        self.assertEqual(req.extras, ("cli",))
        self.assertEqual(req.url, "file:///tmp/pkg.whl")
        self.assertEqual(req.marker, 'sys_platform == "linux"')
        self.assertEqual(
            str(req), 'pkg[cli] @ file:///tmp/pkg.whl ; sys_platform == "linux"'
        )

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_requirement("  \tpkg>=1 \t"), parse_requirement("pkg>=1"))

    def test_marker_without_specifiers(self) -> None:
        req = parse_requirement("pkg;os_name=='nt'")
        self.assertEqual(req.marker, 'os_name == "nt"')
        self.assertEqual(str(req), 'pkg; os_name == "nt"')


class TestMarkers(unittest.TestCase):
    def marker(self, text: str) -> str | None:
        return parse_requirement(f"pkg; {text}").marker

    def test_whitespace_and_quotes_are_normalized(self) -> None:
        self.assertEqual(
            self.marker("python_version>='3.8'   and   os_name  !=  'nt'"),
            'python_version >= "3.8" and os_name != "nt"',
        )

    def test_parentheses_are_preserved(self) -> None:
        self.assertEqual(
            self.marker("os_name=='nt' and (python_version<'3.12' or extra=='test')"),
            'os_name == "nt" and (python_version < "3.12" or extra == "test")',
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            self.marker("((extra == 'a'))"),
            '((extra == "a"))',
        )

    def test_in_and_not_in_operators(self) -> None:
        self.assertEqual(
            self.marker("'linux' in sys_platform or 'arm'   not \t in platform_machine"),
            '"linux" in sys_platform or "arm" not in platform_machine',
        )

    def test_string_containing_double_quote_keeps_single_quotes(self) -> None:
        self.assertEqual(self.marker("platform_version == 'a\"b'"), "platform_version == 'a\"b'")

    def test_every_variable_is_accepted(self) -> None:
        for variable in (
            "os_name",
            "sys_platform",
            "platform_machine",
            "platform_python_implementation",
            "platform_release",
            "platform_system",
            "platform_version",
            "python_version",
            "python_full_version",
            "implementation_name",
            "implementation_version",
            "extra",
        ):
            with self.subTest(variable=variable):
                self.assertEqual(self.marker(f"{variable} == 'x'"), f'{variable} == "x"')

    def test_keyword_prefix_in_variable_is_not_a_keyword(self) -> None:
        with self.assertRaises(InvalidRequirementError):
            parse_requirement("pkg; os_name == 'nt' andos_name == 'x'")


class TestParseRequirementErrors(unittest.TestCase):
    def assertInvalid(self, text: str, fragment: str) -> None:
        with self.assertRaises(InvalidRequirementError) as context:
            parse_requirement(text)
        self.assertIn(fragment, str(context.exception))

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 1, b"pkg", ["pkg"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_requirement(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(InvalidRequirementError, ValueError))

    def test_blank(self) -> None:
        for text in ("", "   ", "\t"):
            with self.subTest(text=text):
                self.assertInvalid(text, "blank")

    def test_missing_name(self) -> None:
        self.assertInvalid(">=1.0", "expected a package name at column 1")

    def test_invalid_name_start(self) -> None:
        self.assertInvalid("-pkg", "expected a package name")

    def test_bad_extras(self) -> None:
        self.assertInvalid("pkg[", "expected an extra name")
        self.assertInvalid("pkg[a b]", "expected ',' or ']'")
        self.assertInvalid("pkg[a,]", "expected an extra name")

    def test_operator_without_version(self) -> None:
        self.assertInvalid("pkg>=", "expected a version")

    def test_trailing_comma_in_specifiers(self) -> None:
        self.assertInvalid("pkg>=1,", "expected a version operator")

    def test_unknown_operator(self) -> None:
        self.assertInvalid("pkg=>1", "unexpected text at column 4")

    def test_bad_parentheses(self) -> None:
        self.assertInvalid("pkg()", "expected a version specifier")
        self.assertInvalid("pkg(>=1", "expected ')'")

    def test_bad_wildcards(self) -> None:
        for text in ("pkg>=1.*", "pkg==1*", "pkg==1.*.2", "pkg==*"):
            with self.subTest(text=text):
                self.assertInvalid(text, "wildcard")

    def test_url_errors(self) -> None:
        self.assertInvalid("pkg @", "expected a URL")
        self.assertInvalid("pkg @ example.com/pkg.whl", "scheme")

    def test_url_and_specifiers_cannot_mix(self) -> None:
        self.assertInvalid("pkg>=1 @ https://example.com/x.whl", "unexpected text")

    def test_trailing_garbage(self) -> None:
        self.assertInvalid("pkg>=1.0 extra", "unexpected text at column 10")

    def test_marker_errors(self) -> None:
        cases = {
            "pkg;": "expected an environment marker",
            "pkg; ": "expected an environment marker",
            "pkg; os_name": "expected a marker operator",
            "pkg; os_name ==": "expected a marker variable or quoted string",
            "pkg; unknown_var == 'x'": "unknown marker variable",
            "pkg; os_name == 'nt' and": "expected a marker variable",
            "pkg; (os_name == 'nt'": "expected ')' in marker",
            "pkg; os_name == 'nt": "expected a marker variable or quoted string",
            "pkg; os_name == 'nt' xor extra == 'a'": "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                self.assertInvalid(text, fragment)


class TestRequirementOutput(unittest.TestCase):
    def test_to_dict(self) -> None:
        req = parse_requirement("My_Pkg[B,a]>=1,<2; extra == 'x'")
        self.assertEqual(
            req.to_dict(),
            {
                "name": "My_Pkg",
                "normalized_name": "my-pkg",
                "extras": ["a", "b"],
                "specifiers": [["<", "2"], [">=", "1"]],
                "url": None,
                "marker": 'extra == "x"',
                "requirement": 'my-pkg[a,b]<2,>=1; extra == "x"',
            },
        )

    def test_canonical_text_round_trips(self) -> None:
        for text in (
            "Requests[Socks]>=2,<3;python_version<'3.12'",
            "pkg @ https://example.com/a.whl ; os_name=='nt'",
            "pkg (==1.*)",
            "pkg",
        ):
            with self.subTest(text=text):
                req = parse_requirement(text)
                reparsed = parse_requirement(str(req))
                self.assertEqual(str(reparsed), str(req))
                self.assertEqual(reparsed.to_dict(), {**req.to_dict(), "name": req.normalized_name})

    def test_requirement_is_hashable_and_frozen(self) -> None:
        req = parse_requirement("pkg>=1")
        self.assertEqual(hash(req), hash(parse_requirement("pkg >= 1")))
        with self.assertRaises(AttributeError):
            req.name = "other"  # type: ignore[misc]


class TestListDependencies(unittest.TestCase):
    def test_sorted_by_normalized_name_then_text(self) -> None:
        listed = list_dependencies(["Zeta", "alpha>=2", "Alpha<1", "beta"])
        self.assertEqual(
            [str(req) for req in listed], ["alpha<1", "alpha>=2", "beta", "zeta"]
        )

    def test_order_independent(self) -> None:
        entries = ["b", "a[x]", "c; os_name == 'nt'"]
        self.assertEqual(list_dependencies(entries), list_dependencies(reversed(entries)))

    def test_empty(self) -> None:
        self.assertEqual(list_dependencies([]), ())

    def test_accepts_generators(self) -> None:
        listed = list_dependencies(text for text in ("b", "a"))
        self.assertEqual([req.normalized_name for req in listed], ["a", "b"])

    def test_rejects_bare_string_and_non_iterables(self) -> None:
        for value in ("pkg", b"pkg", 3, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                list_dependencies(value)  # type: ignore[arg-type]

    def test_invalid_entry_propagates(self) -> None:
        with self.assertRaises(InvalidRequirementError):
            list_dependencies(["good", "bad!"])
        with self.assertRaises(TypeError):
            list_dependencies(["good", 5])  # type: ignore[list-item]


class TestListPyprojectDependencies(unittest.TestCase):
    def test_reads_parsed_toml(self) -> None:
        document = tomllib.loads(
            """
            [project]
            name = "demo"
            dependencies = ["Requests>=2", "click", "attrs; python_version<'3.12'"]

            [project.optional-dependencies]
            Test_Tools = ["pytest>=8", "Coverage[toml]"]
            docs = []
            """
        )
        listing = list_pyproject_dependencies(document)
        self.assertIsInstance(listing, PyprojectDependencies)
        self.assertEqual(
            listing.to_dict(),
            {
                "dependencies": ['attrs; python_version < "3.12"', "click", "requests>=2"],
                "optional_dependencies": {
                    "docs": [],
                    "test-tools": ["coverage[toml]", "pytest>=8"],
                },
            },
        )
        self.assertEqual(list(listing.optional_dependencies), ["docs", "test-tools"])

    def test_missing_tables_yield_empty_listing(self) -> None:
        for document in ({}, {"project": {}}, {"tool": {"x": 1}}):
            with self.subTest(document=document):
                listing = list_pyproject_dependencies(document)
                self.assertEqual(listing.dependencies, ())
                self.assertEqual(listing.optional_dependencies, {})

    def test_type_errors(self) -> None:
        cases = [
            [],
            {"project": []},
            {"project": {"dependencies": "requests"}},
            {"project": {"dependencies": {"requests": "*"}}},
            {"project": {"optional-dependencies": ["test"]}},
            {"project": {"optional-dependencies": {"test": "pytest"}}},
            {"project": {"optional-dependencies": {1: ["pytest"]}}},
        ]
        for document in cases:
            with self.subTest(document=document), self.assertRaises(TypeError):
                list_pyproject_dependencies(document)  # type: ignore[arg-type]

    def test_invalid_group_name(self) -> None:
        with self.assertRaises(ValueError):
            list_pyproject_dependencies({"project": {"optional-dependencies": {"bad group": []}}})

    def test_duplicate_normalized_group_names(self) -> None:
        document = {"project": {"optional-dependencies": {"Test_X": [], "test-x": []}}}
        with self.assertRaises(ValueError) as context:
            list_pyproject_dependencies(document)
        self.assertIn("duplicate", str(context.exception))

    def test_invalid_requirement_in_group(self) -> None:
        document = {"project": {"optional-dependencies": {"test": ["pytest>="]}}}
        with self.assertRaises(InvalidRequirementError):
            list_pyproject_dependencies(document)


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.python_dependency_tree_parser import (
    PINNED,
    RANGED,
    UNPINNED,
    DependencySpec,
    count_by_classification,
    parse_pyproject_toml,
    parse_requirement,
    parse_requirements_txt,
)


class TestParseRequirement(unittest.TestCase):
    def test_exact_pin_is_pinned(self) -> None:
        spec = parse_requirement("requests==2.31.0")
        self.assertEqual(spec.name, "requests")
        self.assertEqual(spec.specifier, "==2.31.0")
        self.assertEqual(spec.classification, PINNED)

    def test_arbitrary_equality_is_pinned(self) -> None:
        self.assertEqual(parse_requirement("legacy===1.0-custom").classification, PINNED)

    def test_exact_pin_with_extra_bounds_is_pinned(self) -> None:
        self.assertEqual(parse_requirement("pkg>=1,==1.2").classification, PINNED)

    def test_ranges_are_ranged(self) -> None:
        for text in ("pkg>=1.0", "pkg>=1.0,<2", "pkg~=1.4", "pkg!=1.3", "pkg<3", "pkg>0.1", "pkg<=2.0"):
            with self.subTest(text=text):
                self.assertEqual(parse_requirement(text).classification, RANGED)

    def test_wildcard_equality_is_ranged(self) -> None:
        spec = parse_requirement("django==4.2.*")
        self.assertEqual(spec.specifier, "==4.2.*")
        self.assertEqual(spec.classification, RANGED)

    def test_bare_name_is_unpinned(self) -> None:
        spec = parse_requirement("numpy")
        self.assertEqual(spec.specifier, "")
        self.assertEqual(spec.classification, UNPINNED)

    def test_name_is_normalised(self) -> None:
        self.assertEqual(parse_requirement("Zope.Interface_Extra").name, "zope-interface-extra")

    def test_extras_are_sorted_and_normalised(self) -> None:
        spec = parse_requirement("uvicorn[Standard, b_ext , standard]>=0.20")
        self.assertEqual(spec.extras, ("b-ext", "standard"))
        self.assertEqual(spec.classification, RANGED)

    def test_empty_extras_allowed(self) -> None:
        self.assertEqual(parse_requirement("pkg[]").extras, ())

    def test_whitespace_and_parentheses(self) -> None:
        spec = parse_requirement("  pkg ( >= 1.0 , < 2.0 )  ")
        self.assertEqual(spec.raw, "pkg ( >= 1.0 , < 2.0 )")
        self.assertEqual(spec.specifier, ">=1.0,<2.0")

    def test_marker_is_kept(self) -> None:
        spec = parse_requirement('tomli>=2; python_version < "3.11"')
        self.assertEqual(spec.specifier, ">=2")
        self.assertEqual(spec.marker, 'python_version < "3.11"')

    def test_unpinned_with_marker(self) -> None:
        spec = parse_requirement('colorama ; sys_platform == "win32"')
        self.assertEqual(spec.classification, UNPINNED)
        self.assertEqual(spec.marker, 'sys_platform == "win32"')

    def test_direct_reference_is_pinned(self) -> None:
        spec = parse_requirement('pkg @ https://example.com/pkg-1.0.tar.gz ; python_version >= "3.11"')
        self.assertEqual(spec.url, "https://example.com/pkg-1.0.tar.gz")
        self.assertEqual(spec.marker, 'python_version >= "3.11"')
        self.assertEqual(spec.specifier, "")
        self.assertEqual(spec.classification, PINNED)

    def test_versions_with_release_segments(self) -> None:
        for version in ("1!2.0", "1.0a1", "1.0rc2", "1.0.post1", "1.0.dev3", "1.0+local.7", "v2.0"):
            with self.subTest(version=version):
                self.assertEqual(parse_requirement(f"pkg=={version}").classification, PINNED)

    def test_metadata_is_copied(self) -> None:
        spec = parse_requirement("pkg", source="custom", group="docs", line=7)
        self.assertEqual((spec.source, spec.group, spec.line), ("custom", "docs", 7))

    def test_to_dict(self) -> None:
        self.assertEqual(
            parse_requirement("pkg[x]==1.0").to_dict(),
            {
                "source": "",
                "group": "",
                "line": None,
                "raw": "pkg[x]==1.0",
                "name": "pkg",
                "extras": ("x",),
                "specifier": "==1.0",
                "url": "",
                "marker": "",
                "classification": PINNED,
            },
        )

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirement(None)  # type: ignore[arg-type]

    def test_invalid_requirements_rejected(self) -> None:
        invalid = [
            "",
            "   ",
            "-pkg",
            "pkg-",
            "pkg[extra",
            "pkg[bad extra]",
            "pkg==",
            "pkg>=1.0,",
            "pkg=>1.0",
            "pkg==1.0 2.0",
            "pkg>=1.*",
            "pkg==1.x.*",
            "pkg==not-a-version",
            "pkg (>=1.0",
            "pkg>=1.0;",
            "pkg @ ",
            "pkg @ not a url",
            "pkg @ https://example.com/x.whl ;",
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_requirement(text)


class TestParseRequirementsTxt(unittest.TestCase):
    def test_classifies_each_line_in_order(self) -> None:
        text = (
            "# Graded fixture for a public repo\n"
            "\n"
            "requests==2.31.0\n"
            "flask>=2.0,<3  # web framework\n"
            "numpy\n"
        )
        specs = parse_requirements_txt(text)
        self.assertEqual(
            [(spec.line, spec.name, spec.classification) for spec in specs],
            [(3, "requests", PINNED), (4, "flask", RANGED), (5, "numpy", UNPINNED)],
        )
        self.assertTrue(all(spec.source == "requirements.txt" for spec in specs))

    def test_option_lines_skipped(self) -> None:
        text = (
            "-r base.txt\n"
            "-c constraints.txt\n"
            "--index-url https://example.com/simple\n"
            "-e ./local-package\n"
            "attrs==23.1.0\n"
        )
        self.assertEqual([spec.name for spec in parse_requirements_txt(text)], ["attrs"])

    def test_continuations_and_hashes(self) -> None:
        text = "certifi==2024.2.2 \\\n    --hash=sha256:abc123 \\\n    --hash=sha256:def456\nidna\n"
        specs = parse_requirements_txt(text)
        self.assertEqual([(spec.line, spec.raw) for spec in specs], [(1, "certifi==2024.2.2"), (4, "idna")])

    def test_trailing_backslash_at_end_of_file(self) -> None:
        self.assertEqual(parse_requirements_txt("six \\")[0].name, "six")

    def test_hash_inside_url_is_not_a_comment(self) -> None:
        spec = parse_requirements_txt("pkg @ https://example.com/pkg.whl#sha256=abc\n")[0]
        self.assertEqual(spec.url, "https://example.com/pkg.whl#sha256=abc")

    def test_empty_text(self) -> None:
        self.assertEqual(parse_requirements_txt(""), [])
        self.assertEqual(parse_requirements_txt("# only a comment\n\n"), [])

    def test_invalid_line_reports_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^line 2: "):
            parse_requirements_txt("ok==1.0\nbroken==\n")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirements_txt(b"pkg")  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        text = "b>=1\na==2\nc\n"
        self.assertEqual(parse_requirements_txt(text), parse_requirements_txt(text))


PYPROJECT = """
[project]
name = "private-repo-service"
dependencies = [
    "httpx>=0.27",
    "pydantic==2.6.1",
    "rich",
]

[project.optional-dependencies]
test = ["pytest~=8.0"]
docs = ["mkdocs==1.5.3"]

[dependency-groups]
lint = ["ruff", {include-group = "typing"}]
typing = ["mypy>=1.8"]
"""


class TestParsePyprojectToml(unittest.TestCase):
    def test_reads_all_dependency_tables_in_fixed_order(self) -> None:
        specs = parse_pyproject_toml(PYPROJECT)
        self.assertEqual(
            [(spec.group, spec.name, spec.classification) for spec in specs],
            [
                ("dependencies", "httpx", RANGED),
                ("dependencies", "pydantic", PINNED),
                ("dependencies", "rich", UNPINNED),
                ("optional:docs", "mkdocs", PINNED),
                ("optional:test", "pytest", RANGED),
                ("group:lint", "ruff", UNPINNED),
                ("group:typing", "mypy", RANGED),
            ],
        )
        self.assertTrue(all(spec.source == "pyproject.toml" and spec.line is None for spec in specs))

    def test_missing_tables_yield_nothing(self) -> None:
        self.assertEqual(parse_pyproject_toml(""), [])
        self.assertEqual(parse_pyproject_toml('[project]\nname = "x"\n'), [])

    def test_invalid_toml_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid TOML"):
            parse_pyproject_toml("[project\n")

    def test_wrong_shapes_rejected(self) -> None:
        invalid = [
            'project = "x"',
            "[project]\ndependencies = \"requests\"",
            "[project]\ndependencies = [1]",
            "[project]\noptional-dependencies = []",
            "[project.optional-dependencies]\ntest = \"pytest\"",
            'dependency-groups = "x"',
            "[dependency-groups]\nlint = [{other = \"x\"}]",
            "[project]\ndependencies = [{include-group = \"x\"}]",
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_pyproject_toml(text)

    def test_invalid_requirement_reports_table_path(self) -> None:
        text = '[dependency-groups]\ndev = [{include-group = "lint"}, "pkg=="]\nlint = []\n'
        with self.assertRaisesRegex(ValueError, r"^dependency-groups\.dev\[1\]: "):
            parse_pyproject_toml(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pyproject_toml({})  # type: ignore[arg-type]


class TestCountByClassification(unittest.TestCase):
    def test_counts_include_all_keys(self) -> None:
        self.assertEqual(count_by_classification([]), {PINNED: 0, RANGED: 0, UNPINNED: 0})

    def test_counts_pyproject(self) -> None:
        self.assertEqual(
            count_by_classification(parse_pyproject_toml(PYPROJECT)),
            {PINNED: 2, RANGED: 3, UNPINNED: 2},
        )

    def test_accepts_any_iterable(self) -> None:
        specs = parse_requirements_txt("a==1\nb\n")
        counts = count_by_classification(spec for spec in specs)
        self.assertIsInstance(specs[0], DependencySpec)
        self.assertEqual(list(counts), [PINNED, RANGED, UNPINNED])
        self.assertEqual(counts, {PINNED: 1, RANGED: 0, UNPINNED: 1})


if __name__ == "__main__":
    unittest.main()

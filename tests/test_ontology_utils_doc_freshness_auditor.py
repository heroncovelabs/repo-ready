import unittest

from repo_ready.ontology_utils_doc_freshness_auditor import (
    MISSING_PATH,
    MISSING_SYMBOL,
    DocFinding,
    audit_doc_freshness,
    render_markdown,
)

MANIFEST = {
    "README.md": [],
    "LICENSE": [],
    "docs/guide.md": [],
    "src/app/__init__.py": ["create_app"],
    "src/app/config.py": ["Config", "Config.load", "load_config"],
    "tests/test_config.py": ["ConfigTest", "ConfigTest::test_load"],
}


def audit(text, document="README.md", **options):
    return audit_doc_freshness({document: text}, MANIFEST, **options)


def stale(text, document="README.md", **options):
    report = audit(text, document, **options)
    return [(f.kind, f.reference) for f in report.findings]


class TestPaths(unittest.TestCase):
    def test_existing_paths_are_fresh(self):
        report = audit(
            "`src/app/config.py` `src/app/` `src/app` `config.py` `LICENSE` "
            "`./docs/guide.md` `src/app/config.py:12` `src/app/config.py#L3-L9`\n"
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.references_checked, 8)

    def test_missing_paths_are_reported(self):
        for token in ("src/app/gone.py", "gone.md", "lib/", "src/old", "LICENSE/"):
            with self.subTest(token=token):
                self.assertEqual(stale(f"See `{token}`."), [(MISSING_PATH, token)])

    def test_path_resolves_from_document_directory(self):
        self.assertEqual(stale("`guide.md` `../LICENSE`", "docs/guide.md"), [])

    def test_prose_globs_and_commands_are_not_paths(self):
        report = audit(
            "`read/write` `os.path` `python -m pytest` `src/*.py` `<name>.py` "
            "`--format` `.` `/etc/hosts` `https://example.com/a.py`"
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.references_checked, 0)


class TestLinks(unittest.TestCase):
    def test_relative_links_resolve_from_document(self):
        text = "[a](../LICENSE) [b](guide.md#top) [c](../src/) ![d](<guide.md>)"
        self.assertEqual(stale(text, "docs/guide.md"), [])

    def test_broken_links_and_definitions(self):
        text = "[a](gone.md) [b](LICENSE)\n[ref]: docs/old.md\n[up](../x.md)"
        self.assertEqual(
            stale(text),
            [
                (MISSING_PATH, "gone.md"),
                (MISSING_PATH, "docs/old.md"),
                (MISSING_PATH, "../x.md"),
            ],
        )

    def test_external_and_code_links_are_ignored(self):
        text = "[w](https://example.com) [s](#a) [r](/abs.md) `[x](no.md)`"
        self.assertEqual(audit(text).references_checked, 0)


class TestSymbols(unittest.TestCase):
    def test_known_symbols_are_fresh(self):
        text = (
            "`load_config()` `Config.load()` `load()` `config.load_config(path)` "
            "`app.config.Config.load()` `app.create_app()` "
            "`src/app/config.py::Config::load` `config.py::load_config()` "
            "`tests/test_config.py::ConfigTest::test_load[case]`"
        )
        report = audit(text)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.references_checked, 9)

    def test_stale_symbols_are_reported(self):
        for token in (
            "save_config()",
            "Config.save()",
            "other.load_config()",
            "src/app/config.py::create_app",
        ):
            with self.subTest(token=token):
                self.assertEqual(stale(f"`{token}`"), [(MISSING_SYMBOL, token)])

    def test_scoped_reference_to_missing_file(self):
        self.assertEqual(
            stale("`src/gone.py::Config`"), [(MISSING_PATH, "src/gone.py::Config")]
        )

    def test_builtins_and_stdlib_calls_are_skipped(self):
        report = audit("`print()` `os.getenv()` `json.loads(x)` `str.join()`")
        self.assertTrue(report.ok)
        self.assertEqual(report.references_checked, 0)

    def test_bare_identifiers_are_opt_in(self):
        text = "`old_helper` `OldClass` `load_config` `word` `PASS`"
        self.assertEqual(stale(text), [])
        self.assertEqual(
            stale(text, include_bare_identifiers=True),
            [(MISSING_SYMBOL, "OldClass"), (MISSING_SYMBOL, "old_helper")],
        )


class TestMarkdownHandling(unittest.TestCase):
    def test_fenced_blocks_are_ignored(self):
        text = "````\n```\n`gone.py`\n````\n~~~sh\n[a](gone.md)\n~~~\n`late.py`"
        report = audit(text)
        self.assertEqual([(f.line, f.reference) for f in report.findings], [(8, "late.py")])

    def test_link_with_code_text_checks_both(self):
        self.assertEqual(
            stale("[`gone.py`](src/gone.py)"),
            [(MISSING_PATH, "gone.py"), (MISSING_PATH, "src/gone.py")],
        )

    def test_ignore_list(self):
        report = audit("`gone.py` [a](gone.md)", ignore=["gone.py", "gone.md"])
        self.assertTrue(report.ok)


class TestReport(unittest.TestCase):
    def test_sorted_deduplicated_and_order_independent(self):
        documents = {"b.md": "`z.py` `a.py` `z.py`", "a.md": "`q.py`"}
        report = audit_doc_freshness(documents, MANIFEST)
        again = audit_doc_freshness(
            dict(reversed(documents.items())), dict(reversed(MANIFEST.items()))
        )
        self.assertEqual(report, again)
        self.assertEqual(
            [(f.document, f.reference) for f in report.findings],
            [("a.md", "q.py"), ("b.md", "a.py"), ("b.md", "z.py")],
        )
        self.assertEqual((report.documents_checked, report.references_checked), (2, 3))

    def test_to_dict(self):
        finding = DocFinding(
            "README.md", 1, MISSING_PATH, "gone.py", "path 'gone.py' does not exist"
        )
        self.assertEqual(
            audit("`gone.py`").to_dict(),
            {
                "ok": False,
                "documents_checked": 1,
                "references_checked": 1,
                "findings": [finding.to_dict()],
            },
        )

    def test_render_markdown_for_public_and_private_repo_docs(self):
        report = audit("The public repo and private repo keep `gone.py`.")
        self.assertEqual(
            render_markdown(report),
            "# Graded documentation freshness\n\nStatus: FAIL\n"
            "Documents checked: 1\nReferences checked: 1\n\n"
            "- README.md:1 [missing_path] path 'gone.py' does not exist\n\n"
            "The Ormas team\n",
        )

    def test_empty_inputs(self):
        report = audit_doc_freshness({}, {})
        self.assertTrue(report.ok)
        self.assertIn("Status: PASS", render_markdown(report))


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self):
        cases = [
            ([], {}),
            ({}, []),
            ({1: "x"}, {}),
            ({"a.md": b"x"}, {}),
            ({}, {"a.py": "name"}),
            ({}, {"a.py": None}),
            ({}, {"a.py": [1]}),
        ]
        for documents, manifest in cases:
            with self.subTest(documents=documents, manifest=manifest):
                with self.assertRaises(TypeError):
                    audit_doc_freshness(documents, manifest)

    def test_value_errors(self):
        manifests = [
            {"": []},
            {".": []},
            {"/abs.py": []},
            {"../up.py": []},
            {"C:\\x.py": []},
            {"a.py": [" "]},
            {"a.py": [], "./a.py": []},
        ]
        for manifest in manifests:
            with self.subTest(manifest=manifest):
                with self.assertRaises(ValueError):
                    audit_doc_freshness({}, manifest)

    def test_duplicate_document_and_string_ignore(self):
        with self.assertRaises(ValueError):
            audit_doc_freshness({"a.md": "", "./a.md": ""}, {})
        with self.assertRaises(TypeError):
            audit_doc_freshness({}, {}, ignore="a.py")


if __name__ == "__main__":
    unittest.main()

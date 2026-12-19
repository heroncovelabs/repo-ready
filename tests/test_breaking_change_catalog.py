import re
import textwrap
import unittest

from repo_ready.breaking_change_catalog import (
    BREAKING_RULES,
    LANGUAGES,
    BreakingHit,
    BreakingRule,
    group_hits_by_rule,
    language_for_path,
    scan_breaking_changes,
)


def scan(path: str, source: str, **kwargs) -> list[BreakingHit]:
    return scan_breaking_changes({path: textwrap.dedent(source)}, **kwargs)


def rule_ids(hits: list[BreakingHit]) -> list[str]:
    return [hit.rule_id for hit in hits]


class TestCatalog(unittest.TestCase):
    def test_rule_ids_are_unique_and_patterns_compile(self) -> None:
        ids = [rule.rule_id for rule in BREAKING_RULES]
        self.assertEqual(len(ids), len(set(ids)))
        for rule in BREAKING_RULES:
            re.compile(rule.pattern)
            self.assertTrue(rule.languages)
            self.assertTrue(set(rule.languages) <= set(LANGUAGES))
            self.assertTrue(rule.message and rule.codemod_hint and rule.remediation)

    def test_every_language_is_covered(self) -> None:
        covered = {lang for rule in BREAKING_RULES for lang in rule.languages}
        self.assertEqual(covered, set(LANGUAGES))

    def test_language_for_path(self) -> None:
        self.assertEqual(language_for_path("pkg/mod.py"), "python")
        self.assertEqual(language_for_path("stubs/mod.pyi"), "python")
        self.assertEqual(language_for_path("web/app.JSX"), "node")
        self.assertEqual(language_for_path("lib/index.cjs"), "node")
        self.assertEqual(language_for_path("src/app.tsx"), "typescript")
        self.assertEqual(language_for_path("src/mod.mts"), "typescript")
        self.assertIsNone(language_for_path("README.md"))
        self.assertIsNone(language_for_path("Makefile"))
        self.assertIsNone(language_for_path("dir.py/.py"))


class TestPythonRules(unittest.TestCase):
    def test_collections_abc_alias(self) -> None:
        hits = scan(
            "mod.py",
            """\
            import collections
            if isinstance(x, collections.Mapping):
                pass
            ok = collections.abc.Mapping
            od = collections.OrderedDict()
            """,
        )
        self.assertEqual(rule_ids(hits), ["PY001"])
        hit = hits[0]
        self.assertEqual((hit.path, hit.line, hit.column), ("mod.py", 2, 18))
        self.assertEqual(hit.match, "collections.Mapping")
        self.assertEqual(hit.language, "python")
        self.assertIn("collections.abc", hit.remediation)
        self.assertEqual(hit.citation, "mod.py:2")

    def test_from_collections_import_abc(self) -> None:
        hits = scan(
            "mod.py",
            """\
            from collections import OrderedDict, Mapping
            from collections import OrderedDict
            from collections.abc import Mapping
            """,
        )
        self.assertEqual([(h.rule_id, h.line) for h in hits], [("PY002", 1)])

    def test_asyncio_removed_apis(self) -> None:
        hits = scan(
            "mod.py",
            """\
            @asyncio.coroutine
            def old():
                yield from asyncio.async(work())
            spec = inspect.getargspec(old)
            """,
        )
        self.assertEqual(
            [(h.rule_id, h.line) for h in hits],
            [("PY003", 1), ("PY004", 3), ("PY005", 4)],
        )
        self.assertIn("async def", hits[0].remediation)
        self.assertIn("ensure_future", hits[1].remediation)

    def test_pydantic_v1_apis(self) -> None:
        hits = scan(
            "models.py",
            """\
            class User(BaseModel):
                @validator("name")
                def check(cls, v):
                    return v

                @pydantic.root_validator(pre=True)
                def whole(cls, values):
                    return values

            user = User.parse_obj(data)
            """,
        )
        self.assertEqual(
            [(h.rule_id, h.line, h.column) for h in hits],
            [("PY101", 2, 5), ("PY102", 6, 5), ("PY103", 10, 12)],
        )
        self.assertIn("bump-pydantic", hits[0].codemod_hint)
        self.assertIn("field_validator", hits[0].remediation)
        self.assertIn("model_validator", hits[1].remediation)

    def test_pydantic_v2_apis_are_clean(self) -> None:
        hits = scan(
            "models.py",
            """\
            @field_validator("name")
            @model_validator(mode="after")
            user = User.model_validate(data)
            """,
        )
        self.assertEqual(hits, [])

    def test_python_comments_are_skipped(self) -> None:
        hits = scan("mod.py", "    # collections.Mapping was removed\n")
        self.assertEqual(hits, [])

    def test_js_rules_do_not_apply_to_python(self) -> None:
        self.assertEqual(scan("mod.py", "buf = Buffer(10)\nurl.parse(x)\n"), [])


class TestNodeAndTypeScriptRules(unittest.TestCase):
    def test_url_parse_and_buffer(self) -> None:
        hits = scan(
            "lib/net.js",
            """\
            const parsed = url.parse(req.url);
            const a = new Buffer(10);
            const b = Buffer('abc');
            const c = Buffer.from('abc');
            const d = MyBuffer(1);
            """,
        )
        self.assertEqual(
            [(h.rule_id, h.line, h.column) for h in hits],
            [("JS001", 1, 16), ("JS002", 2, 11), ("JS002", 3, 11)],
        )
        self.assertEqual(hits[1].match, "new Buffer(")
        self.assertIn("new URL", hits[0].remediation)
        self.assertIn("Buffer.from", hits[1].remediation)

    def test_node_removed_helpers(self) -> None:
        hits = scan("a.mjs", "util.isArray(x);\nfs.exists(p, cb);\nfs.existsSync(p);\n")
        self.assertEqual([(h.rule_id, h.line) for h in hits], [("JS003", 1), ("JS004", 2)])

    def test_react_rules(self) -> None:
        hits = scan(
            "src/App.jsx",
            """\
            const Old = React.createClass({
              componentWillMount() {},
              UNSAFE_componentWillUpdate() {},
            });
            ReactDOM.render(<Old />, root);
            """,
        )
        self.assertEqual(
            [(h.rule_id, h.line) for h in hits],
            [("JS101", 1), ("JS103", 2), ("JS102", 5)],
        )
        self.assertEqual(hits[0].codemod_hint, "npx react-codemod class")
        self.assertIn("createRoot", hits[2].remediation)

    def test_node_rules_apply_to_typescript(self) -> None:
        hits = scan("src/server.ts", "const u = url.parse(raw);\n")
        self.assertEqual(rule_ids(hits), ["JS001"])
        self.assertEqual(hits[0].language, "typescript")

    def test_typescript_module_keyword(self) -> None:
        hits = scan(
            "src/types.ts",
            """\
            module Shapes {
            export declare module Legacy.Inner {
            declare module "some-lib" {
            namespace Fine {
            """,
        )
        self.assertEqual([(h.rule_id, h.line) for h in hits], [("TS001", 1), ("TS001", 2)])

    def test_typescript_only_rule_skips_javascript(self) -> None:
        self.assertEqual(scan("src/types.js", "module Shapes {\n"), [])

    def test_js_comments_are_skipped(self) -> None:
        hits = scan(
            "a.js",
            """\
            // url.parse(x)
            /* new Buffer(1) */
             * React.createClass({})
            """,
        )
        self.assertEqual(hits, [])

    def test_multiple_hits_on_one_line(self) -> None:
        hits = scan("a.js", "f(Buffer(1), url.parse(a), Buffer(2));\n")
        self.assertEqual(
            [(h.rule_id, h.column) for h in hits],
            [("JS002", 3), ("JS001", 14), ("JS002", 28)],
        )


class TestScanBehaviour(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_breaking_changes({}), [])
        self.assertEqual(scan_breaking_changes({"a.py": ""}), [])

    def test_unsupported_extensions_are_ignored(self) -> None:
        files = {"notes.md": "collections.Mapping\n", "data.json": "url.parse(x)"}
        self.assertEqual(scan_breaking_changes(files), [])

    def test_crlf_and_missing_trailing_newline(self) -> None:
        hits = scan_breaking_changes({"a.py": "x = 1\r\ny = collections.Sequence"})
        self.assertEqual([(h.line, h.column) for h in hits], [(2, 5)])

    def test_output_is_sorted_and_deterministic(self) -> None:
        files = {
            "z.js": "url.parse(a)\n",
            "a.py": "x = 1\n@asyncio.coroutine\n",
            "m.ts": "Buffer(1)\n",
        }
        reversed_files = dict(reversed(list(files.items())))
        hits = scan_breaking_changes(files)
        self.assertEqual(hits, scan_breaking_changes(reversed_files))
        self.assertEqual([h.path for h in hits], ["a.py", "m.ts", "z.js"])

    def test_custom_rules_replace_catalog(self) -> None:
        rule = BreakingRule(
            "CUSTOM1", ("python",), r"\bold_api\(", "old_api is gone", "sed", "new_api()"
        )
        hits = scan_breaking_changes(
            {"a.py": "old_api()\ncollections.Mapping\n"}, rules=[rule]
        )
        self.assertEqual([(h.rule_id, h.line, h.remediation) for h in hits],
                         [("CUSTOM1", 1, "new_api()")])

    def test_empty_rules_yield_no_hits(self) -> None:
        self.assertEqual(scan_breaking_changes({"a.py": "collections.Mapping"}, rules=()), [])

    def test_invalid_rule_pattern_raises(self) -> None:
        bad = BreakingRule("BAD", ("python",), "(", "m", "c", "r")
        with self.assertRaises(re.error):
            scan_breaking_changes({"a.py": "x"}, rules=[bad])

    def test_to_dict(self) -> None:
        hit = scan("a.py", "collections.Mapping\n")[0]
        data = hit.to_dict()
        self.assertEqual(data["citation"], "a.py:1")
        self.assertEqual(data["rule_id"], "PY001")
        self.assertEqual(
            set(data),
            {"path", "line", "column", "rule_id", "language", "match", "message",
             "codemod_hint", "remediation", "citation"},
        )


class TestGroupHitsByRule(unittest.TestCase):
    def test_groups_are_sorted_by_rule_and_location(self) -> None:
        hits = scan_breaking_changes(
            {
                "b.js": "Buffer(1)\nurl.parse(x)\n",
                "a.js": "Buffer(2)\n",
            }
        )
        groups = group_hits_by_rule(list(reversed(hits)))
        self.assertEqual(list(groups), ["JS001", "JS002"])
        self.assertEqual([(h.path, h.line) for h in groups["JS002"]],
                         [("a.js", 1), ("b.js", 1)])
        self.assertEqual(len(groups["JS001"]), 1)

    def test_empty(self) -> None:
        self.assertEqual(group_hits_by_rule([]), {})


if __name__ == "__main__":
    unittest.main()

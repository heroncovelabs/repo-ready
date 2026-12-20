import ast
import json
import os
import sys
import tempfile
import textwrap
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

from repo_ready import env_var_contract_checker
from repo_ready.env_var_contract_checker import (
    KINDS,
    UNDECLARED_READ,
    UNUSED_DECLARATION,
    EnvVarFinding,
    checkEnvVarContract,
    findEnvVarReads,
)

# Two declared reads: PORT on line 3 and DEBUG on line 4.
PY = 'import os\n\nPORT = os.environ["PORT"]\nDEBUG = os.getenv("DEBUG", "0")\n'


def kinds(findings: list[EnvVarFinding]) -> list[str]:
    return [finding.kind for finding in findings]


def variables(findings: list[EnvVarFinding]) -> list[str]:
    return [finding.variable for finding in findings]


class TestConstants(unittest.TestCase):
    def test_kinds_are_distinct_and_ordered(self) -> None:
        self.assertEqual(KINDS, ("undeclared_read", "unused_declaration"))
        self.assertEqual(set(KINDS), {UNDECLARED_READ, UNUSED_DECLARATION})
        self.assertEqual(len(KINDS), len(set(KINDS)))


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertEqual(
            sorted(env_var_contract_checker.__all__),
            ["EnvVarFinding", "KINDS", "UNDECLARED_READ", "UNUSED_DECLARATION", "checkEnvVarContract", "findEnvVarReads"],
        )
        for name in env_var_contract_checker.__all__:
            self.assertTrue(hasattr(env_var_contract_checker, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(env_var_contract_checker.check_env_var_contract, checkEnvVarContract)

    def test_module_uses_only_the_standard_library(self) -> None:
        source = Path(env_var_contract_checker.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "typing"}
        self.assertTrue(imported <= allowed, imported - allowed)

    def test_module_import_is_side_effect_free(self) -> None:
        source = Path(env_var_contract_checker.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        allowed_assign = (
            ast.Constant,
            ast.Tuple,
            ast.Set,
            ast.Dict,
            ast.DictComp,
            ast.List,
            ast.UnaryOp,
        )
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.AnnAssign)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.Assign):
                value = node.value
                if isinstance(value, allowed_assign):
                    continue
                if isinstance(value, ast.Name) and value.id == "checkEnvVarContract":
                    continue
                if isinstance(value, ast.BinOp):
                    continue
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset":
                    continue
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "compile":
                    continue
                self.fail(f"unexpected import-time assignment: {ast.dump(value)[:100]}")
                continue
            self.fail(f"unexpected top-level statement: {type(node).__name__}")


class TestFinding(unittest.TestCase):
    def test_is_frozen(self) -> None:
        finding = EnvVarFinding("undeclared_read", "PORT", "app.py", 3, 10, "message")
        with self.assertRaises(FrozenInstanceError):
            finding.variable = "OTHER"  # type: ignore[misc]

    def test_location(self) -> None:
        read = EnvVarFinding(UNDECLARED_READ, "PORT", "app.py", 3, 10, "message")
        self.assertEqual(read.location, "app.py:3:10")
        unused = EnvVarFinding(UNUSED_DECLARATION, "PORT", "", 0, 0, "message")
        self.assertEqual(unused.location, "")

    def test_to_dict_round_trips(self) -> None:
        finding = EnvVarFinding(UNDECLARED_READ, "PORT", "app.py", 3, 10, "message")
        data = finding.to_dict()
        self.assertEqual(
            data,
            {
                "kind": UNDECLARED_READ,
                "variable": "PORT",
                "path": "app.py",
                "line": 3,
                "column": 10,
                "message": "message",
            },
        )
        self.assertEqual(EnvVarFinding(**data), finding)
        json.dumps(data)

    def test_equality_is_by_value(self) -> None:
        self.assertEqual(
            EnvVarFinding(UNDECLARED_READ, "A", "a.py", 1, 1, "m"),
            EnvVarFinding(UNDECLARED_READ, "A", "a.py", 1, 1, "m"),
        )
        self.assertNotEqual(
            EnvVarFinding(UNDECLARED_READ, "A", "a.py", 1, 1, "m"),
            EnvVarFinding(UNDECLARED_READ, "A", "a.py", 1, 2, "m"),
        )
        self.assertNotEqual(
            EnvVarFinding(UNDECLARED_READ, "A", "a.py", 1, 1, "m"),
            EnvVarFinding(UNUSED_DECLARATION, "A", "a.py", 1, 1, "m"),
        )


class TestHappyPaths(unittest.TestCase):
    def test_all_reads_declared_gives_no_findings(self) -> None:
        contract = {"PORT": {"description": "port"}, "DEBUG": {"default": "0"}}
        self.assertEqual(checkEnvVarContract(contract, {"app.py": PY}), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(checkEnvVarContract({}, {}), [])
        self.assertEqual(checkEnvVarContract([], {}), [])
        self.assertEqual(checkEnvVarContract({}, {"app.py": ""}), [])

    def test_undeclared_read_alone(self) -> None:
        findings = checkEnvVarContract({}, {"app.py": PY})
        self.assertEqual(kinds(findings), [UNDECLARED_READ, UNDECLARED_READ])
        self.assertEqual(variables(findings), ["DEBUG", "PORT"])
        debug, port = findings
        self.assertEqual(port.path, "app.py")
        self.assertEqual(port.line, 3)
        self.assertEqual(port.column, 19)
        self.assertEqual(port.location, "app.py:3:19")
        self.assertIn("'PORT'", port.message)
        self.assertIn("app.py:3:19", port.message)
        self.assertIn("not declared", port.message)
        self.assertEqual(debug.path, "app.py")
        self.assertEqual(debug.line, 4)
        self.assertEqual(debug.column, 19)
        self.assertIn("app.py:4:19", debug.message)

    def test_unused_declaration_alone(self) -> None:
        findings = checkEnvVarContract({"UNUSED": {"description": "never read"}}, {"app.py": "import os\n"})
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.kind, UNUSED_DECLARATION)
        self.assertEqual(finding.variable, "UNUSED")
        self.assertEqual(finding.path, "")
        self.assertEqual(finding.line, 0)
        self.assertEqual(finding.column, 0)
        self.assertEqual(finding.location, "")
        self.assertIn("'UNUSED'", finding.message)
        self.assertIn("never read", finding.message)

    def test_both_kinds_sorted_undeclared_first_then_by_name(self) -> None:
        contract = {"ZETA": {"required": True}, "ALPHA": {}, "MID": "a note"}
        files = {"app.py": 'import os\nos.environ["ONLY_READ"]\n'}
        findings = checkEnvVarContract(contract, files)
        self.assertEqual(
            kinds(findings),
            [UNDECLARED_READ, UNUSED_DECLARATION, UNUSED_DECLARATION, UNUSED_DECLARATION],
        )
        self.assertEqual(variables(findings), ["ONLY_READ", "ALPHA", "MID", "ZETA"])

    def test_empty_contract_reports_every_read(self) -> None:
        findings = checkEnvVarContract({}, {"app.py": PY})
        self.assertEqual(variables(findings), ["DEBUG", "PORT"])
        self.assertTrue(all(f.kind == UNDECLARED_READ for f in findings))
        self.assertTrue(all(f.path == "app.py" for f in findings))

    def test_no_files_reports_every_declaration_unused(self) -> None:
        findings = checkEnvVarContract({"B": {}, "A": {}}, {})
        self.assertEqual(variables(findings), ["A", "B"])
        self.assertTrue(all(f.kind == UNUSED_DECLARATION for f in findings))

    def test_declaration_with_no_reads_but_other_files_present(self) -> None:
        files = {"app.py": "import os\n", "web/app.js": "const x = 1;\n"}
        self.assertEqual(variables(checkEnvVarContract({"A": {}}, files)), ["A"])

    def test_optional_declaration_may_be_unread(self) -> None:
        contract = {"PORT": {}, "DEBUG": {}, "OPTIONAL": {"required": False}}
        self.assertEqual(checkEnvVarContract(contract, {"app.py": PY}), [])

    def test_optional_declaration_may_be_read(self) -> None:
        contract = {"PORT": {"required": False}, "DEBUG": {"required": False}}
        self.assertEqual(checkEnvVarContract(contract, {"app.py": PY}), [])

    def test_optional_declaration_still_flags_other_undeclared_reads(self) -> None:
        contract = {"PORT": {"required": False}}
        findings = checkEnvVarContract(contract, {"app.py": PY})
        self.assertEqual(variables(findings), ["DEBUG"])
        self.assertEqual(kinds(findings), [UNDECLARED_READ])

    def test_required_true_and_bare_values(self) -> None:
        contract = {"A": {"required": True}, "B": "some description", "C": None, "D": ["tag"]}
        files = {"app.py": "import os\n" + "".join(f'os.getenv("{name}")\n' for name in "ABCD")}
        self.assertEqual(checkEnvVarContract(contract, files), [])

    def test_required_declared_twice_is_required(self) -> None:
        declarations = [{"name": "PORT"}, {"name": "PORT", "required": False}]
        findings = checkEnvVarContract(declarations, {"app.py": 'import os\nprint("PORT")\n'})
        self.assertEqual(variables(findings), ["PORT"])
        self.assertEqual(kinds(findings), [UNUSED_DECLARATION])

    def test_required_wins_over_optional_whatever_the_order(self) -> None:
        declarations = [{"name": "PORT", "required": False}, {"name": "PORT", "required": True}]
        findings = checkEnvVarContract(declarations, {"app.py": 'import os\nprint("PORT")\n'})
        self.assertEqual(variables(findings), ["PORT"])
        self.assertEqual(kinds(findings), [UNUSED_DECLARATION])

    def test_optional_only_declaration_is_not_unused(self) -> None:
        declarations = [{"name": "PORT", "required": False}, {"name": "PORT", "required": False}]
        self.assertEqual(checkEnvVarContract(declarations, {"app.py": 'import os\nprint("PORT")\n'}), [])

    def test_extra_metadata_never_appears_in_report(self) -> None:
        secret = "s3cr3t-value-should-not-leak"
        contract = {"API_KEY": {"description": secret, "default": secret, "example": secret}, "UNUSED": secret}
        files = {"app.py": 'import os\nos.environ["API_KEY"]\n'}
        findings = checkEnvVarContract(contract, files)
        self.assertEqual(variables(findings), ["UNUSED"])
        self.assertNotIn(secret, repr(findings))

    def test_checker_never_reads_the_process_environment(self) -> None:
        source = 'import os\nvalue = os.environ["PROCESS_ONLY"]\n'
        with mock.patch.dict(os.environ, {"PROCESS_ONLY": "value"}, clear=False):
            with mock.patch.object(os, "getenv", side_effect=AssertionError("should not be called")):
                findings = checkEnvVarContract({}, {"app.py": source})
        self.assertEqual(variables(findings), ["PROCESS_ONLY"])

    def test_file_content_never_leaks_into_findings(self) -> None:
        secret = "source-secret-should-not-leak"
        files = {"app.py": f'import os\nvalue = os.environ["MISSING"]  # {secret}\n'}
        findings = checkEnvVarContract({}, files)
        self.assertEqual(variables(findings), ["MISSING"])
        self.assertNotIn(secret, repr(findings))

    def test_names_are_case_sensitive(self) -> None:
        findings = checkEnvVarContract({"port": {}}, {"app.py": 'import os\nos.environ["PORT"]\n'})
        self.assertEqual(kinds(findings), [UNDECLARED_READ, UNUSED_DECLARATION])
        self.assertEqual(variables(findings), ["PORT", "port"])


class TestPythonReadForms(unittest.TestCase):
    def test_environ_subscript_get_getenv_and_byte_variants(self) -> None:
        source = textwrap.dedent("""\
        import os

        a = os.environ["A"]
        b = os.environ.get("B")
        c = os.environ.get("C", "default")
        d = os.getenv("D")
        e = os.getenv("E", None)
        f = os.getenv(key="F", default="x")
        g = os.getenv(name="G")
        h = os.environb[b"H"]
        i = os.environb.get(b"I")
        j = os.environb.get(b"J", b"default")
        k = os.environ.get(key="K")
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), tuple("ABCDEFGHIJK"))

    def test_mapping_methods_count_as_reads(self) -> None:
        source = textwrap.dedent("""\
        import os

        a = os.environ.pop("A")
        b = os.environ.setdefault("B", "1")
        c = os.environ.__getitem__("C")
        d = os.environ.pop(key="D", default=None)
        e = os.environ.setdefault(key="E", default="x")
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), tuple("ABCDE"))

    def test_import_aliases_and_from_imports(self) -> None:
        source = textwrap.dedent("""\
        import os as operating_system
        from os import environ, getenv as ge
        from os import environ as env
        from os import environb

        operating_system.environ["A"]
        operating_system.getenv("B")
        environ["C"]
        env.get("D", "fallback")
        environb[b"E"]
        ge("F")
        ge(key="G")
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), tuple("ABCDEFG"))

    def test_assigned_aliases(self) -> None:
        source = textwrap.dedent("""\
        import os

        load = os.getenv
        env = os.environ
        env2 = dict(os.environ)
        env3 = os.environ.copy()
        env4 = env

        load("A")
        env["B"]
        env.get("C")
        env2.pop("D")
        env3.setdefault("E", "1")
        env4["F"]
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), tuple("ABCDEF"))

    def test_annotated_alias_assignment(self) -> None:
        source = 'import os\nfrom os import getenv\nload: object = getenv\nload("A")\n'
        self.assertEqual(findEnvVarReads(source, "app.py"), ("A",))

    def test_snippet_without_import_still_scans_os_getenv(self) -> None:
        self.assertEqual(findEnvVarReads('os.getenv("A")\nos.environ["B"]\n', "doc.py"), ("A", "B"))

    def test_other_modules_named_getenv_are_not_assumed_to_be_os(self) -> None:
        source = 'import os\nother.getenv("X")\nother.environ["Y"]\ngetenv("Z")\nenviron["W"]\n'
        self.assertEqual(findEnvVarReads(source, "app.py"), ())

    def test_non_literal_and_dynamic_names_are_skipped(self) -> None:
        source = textwrap.dedent("""\
        import os

        name = "DYNAMIC"
        prefix = "PRE"
        os.environ[name]
        os.getenv(name)
        os.environ.get(f"PREFIX_{name}")
        os.environ[f"{prefix}_SUFFIX"]
        os.getenv("A" + name)
        os.environ[""]
        os.getenv("")
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), ())

    def test_literal_concatenation_and_constant_fstrings_are_reads(self) -> None:
        source = textwrap.dedent("""\
        import os

        a = os.getenv("A" "B")
        b = os.getenv(f"FIXED")
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), ("AB", "FIXED"))

    def test_non_os_lookups_and_unrelated_methods_are_ignored(self) -> None:
        source = textwrap.dedent("""\
        import os
        import config

        config.environ["A"]
        config.getenv("B")
        getenv("C")
        environ["D"]
        {}.get("E")
        os.environ.keys()
        os.environ.items()
        os.environ.update({"F": "1"})
        os.putenv("G", "1")
        os.getenv
        os.environ
        os.environ.copy()
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), ())

    def test_names_in_strings_and_comments_are_ignored(self) -> None:
        source = textwrap.dedent("""\
        # os.getenv("COMMENTED")
        message = "os.environ['IN_STRING']"
        doc = '''os.getenv("IN_DOCSTRING")'''
        import os
        os.environ["REAL"]
        """)
        self.assertEqual(findEnvVarReads(source, "app.py"), ("REAL",))

    def test_unparsable_python_is_skipped(self) -> None:
        self.assertEqual(findEnvVarReads("def oops(:\n    os.environ['BROKEN']\n", "broken.py"), ())
        self.assertEqual(findEnvVarReads("import os\x00\n", "nul.py"), ())
        files = {"broken.py": "def oops(:\n    os.environ['BROKEN']\n", "ok.py": 'import os\nos.environ["OK"]\n'}
        findings = checkEnvVarContract({}, files)
        self.assertEqual([(f.variable, f.path) for f in findings], [("OK", "ok.py")])

    def test_positions_follow_the_key_expression(self) -> None:
        source = 'import os\n\n\nassert os.getenv(\n    "MULTI"\n) == "x"\n'
        findings = checkEnvVarContract({}, {"nested/app.py": source})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].path, "nested/app.py")
        self.assertEqual(findings[0].line, 5)
        self.assertEqual(findings[0].column, 5)

    def test_distinct_reads_on_one_line_are_separate_findings(self) -> None:
        source = 'import os\nos.getenv("A"); os.environ["A"]\n'
        findings = checkEnvVarContract({}, {"app.py": source})
        self.assertEqual([(f.variable, f.line, f.column) for f in findings], [("A", 2, 11), ("A", 2, 28)])

    def test_variable_used_in_subscript_read_is_declared(self) -> None:
        source = 'import os\nPORT = os.environ["PORT"]\n'
        self.assertEqual(checkEnvVarContract({"PORT": {}}, {"app.py": source}), [])


class TestOtherLanguages(unittest.TestCase):
    def test_javascript_forms(self) -> None:
        source = textwrap.dedent("""\
        // process.env.COMMENTED
        const a = process.env.A;
        const b = process.env["B"];
        const c = process.envb.C;
        const d = import.meta.env.D;
        const e = process["env"]["E"];
        const f = process["env"].F;
        const g = process.env['G'];
        const label = "process.env.IN_STRING";
        const tpl = `process.env.IN_TEMPLATE`;
        /* process.env.BLOCK_COMMENT */
        """)
        self.assertEqual(findEnvVarReads(source, "web/app.js"), tuple("ABCDEFG"))

    def test_typescript_and_jsx_suffixes_are_scanned(self) -> None:
        for suffix in ("ts", "tsx", "jsx", "mjs", "cjs", "mts", "cts"):
            with self.subTest(suffix=suffix):
                self.assertEqual(findEnvVarReads("const a = process.env.API;\n", f"web/app.{suffix}"), ("API",))

    def test_javascript_positions_are_one_based(self) -> None:
        source = "const x = 1;\nconst y = process.env.PORT;\n"
        findings = checkEnvVarContract({}, {"index.js": source})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, UNDECLARED_READ)
        self.assertEqual(findings[0].variable, "PORT")
        self.assertEqual(findings[0].path, "index.js")
        self.assertEqual(findings[0].line, 2)
        self.assertEqual(findings[0].column, 23)

    def test_rust_and_go_forms(self) -> None:
        rust = (
            '// Env::var("COMMENTED")\n'
            'let a = Env::var("RUST_A").ok();\n'
            'let b = Env::var_os("RUST_B");\n'
            'let s = "Env::var(\\"IN_STRING\\")";\n'
        )
        go = (
            '// os.Getenv("COMMENTED")\n'
            'a, _ := os.LookupEnv("GO_A")\n'
            'b := os.Getenv("GO_B")\n'
            'c := "os.Getenv(\\"IN_STRING\\")"\n'
        )
        self.assertEqual(findEnvVarReads(rust, "src/main.rs"), ("RUST_A", "RUST_B"))
        self.assertEqual(findEnvVarReads(go, "main.go"), ("GO_A", "GO_B"))

    def test_json_shell_snippets(self) -> None:
        text = json.dumps(
            {"scripts": {"start": "PORT=$PORT node ${API_URL} app", "other": "os.getenv('FROM_PY')"}}
        )
        self.assertEqual(findEnvVarReads(text, "package.json"), ("API_URL", "FROM_PY", "PORT"))
        findings = checkEnvVarContract({}, {"package.json": text})
        self.assertEqual([f.variable for f in findings], ["API_URL", "FROM_PY", "PORT"])
        self.assertTrue(all(f.kind == UNDECLARED_READ for f in findings))

    def test_json_declared_reads_have_no_findings(self) -> None:
        text = json.dumps({"scripts": {"start": "PORT=$PORT node app"}})
        self.assertEqual(checkEnvVarContract({"PORT": {}}, {"package.json": text}), [])

    def test_invalid_json_is_skipped(self) -> None:
        self.assertEqual(findEnvVarReads("{not json", "package.json"), ())
        self.assertEqual(checkEnvVarContract({}, {"package.json": "{not json"}), [])

    def test_notebook_cells_are_scanned(self) -> None:
        notebook = json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "source": ["import os\n", 'os.getenv("NB_A")\n']},
                    {"cell_type": "markdown", "source": ["# os.getenv('NB_MARKDOWN')\n"]},
                    {"cell_type": "code", "source": "import os\nos.getenv('NB_B')\n"},
                ]
            }
        )
        self.assertEqual(findEnvVarReads(notebook, "demo.ipynb"), ("NB_A", "NB_B"))
        findings = checkEnvVarContract({"NB_A": {}}, {"demo.ipynb": notebook})
        self.assertEqual(variables(findings), ["NB_B"])
        self.assertEqual(findings[0].path, "demo.ipynb")

    def test_non_source_files_are_ignored(self) -> None:
        files = {
            "notes.txt": 'os.getenv("TEXT_ONLY")\n',
            "README.md": "process.env.DOCS_ONLY\n",
            "Makefile": "PORT ?= 1\n",
        }
        self.assertEqual(checkEnvVarContract({}, files), [])

    def test_find_reads_with_unknown_suffix(self) -> None:
        self.assertEqual(findEnvVarReads('os.getenv("X")', "script.sh"), ())
        self.assertEqual(findEnvVarReads('os.getenv("X")'), ())

    def test_find_reads_returns_sorted_unique(self) -> None:
        source = 'import os\nos.getenv("B")\nos.getenv("A")\nos.getenv("B")\n'
        self.assertEqual(findEnvVarReads(source, "app.py"), ("A", "B"))


class TestFilesAndPaths(unittest.TestCase):
    def test_accepts_sequence_of_lines(self) -> None:
        lines = ["import os", 'os.environ["FROM_LINES"]']
        findings = checkEnvVarContract({}, {"app.py": lines})
        self.assertEqual(variables(findings), ["FROM_LINES"])
        self.assertEqual(findings[0].line, 2)

    def test_accepts_bytes_content(self) -> None:
        findings = checkEnvVarContract({}, {"app.py": b'import os\nos.environ["BYTES"]\n'})
        self.assertEqual(variables(findings), ["BYTES"])

    def test_accepts_mapping_content(self) -> None:
        findings = checkEnvVarContract({}, {"app.py": {"text": 'import os\nos.environ["MAPPED"]\n'}})
        self.assertEqual(variables(findings), ["MAPPED"])

    def test_paths_are_normalised(self) -> None:
        source = 'import os\nos.environ["PORT"]\n'
        findings = checkEnvVarContract(
            {},
            {"./src/app.py": source, "web\\index.js": "process.env.PORT;\n"},
        )
        self.assertEqual([(f.path, f.variable) for f in findings], [("src/app.py", "PORT"), ("web/index.js", "PORT")])

    def test_absolute_path_below_cwd_is_reported_relative(self) -> None:
        source = 'import os\nos.environ["PORT"]\n'
        absolute = os.path.join(os.getcwd(), "src", "app.py")
        findings = checkEnvVarContract({}, {absolute: source})
        self.assertEqual([f.path for f in findings], ["src/app.py"])

    def test_path_key_that_is_not_a_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, {Path("app.py"): "x"})  # type: ignore[dict-item]

    def test_file_content_of_bad_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, {"app.py": 123})  # type: ignore[dict-item]

    def test_file_lines_of_bad_type_raise(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, {"app.py": ["ok\n", 3]})  # type: ignore[list-item]

    def test_files_of_bad_type_raise(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, 42)  # type: ignore[arg-type]

    def test_file_mapping_without_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, {"app.py": {"other": "x"}})  # type: ignore[dict-item]

    def test_nested_file_mapping_raises_instead_of_recursing(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({}, {"app.py": {"text": {"text": "x"}}})  # type: ignore[dict-item]

    def test_mapping_key_with_none_content_falls_back_to_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text('import os\nos.environ["CONTENT_VAR"]\n', encoding="utf-8")
            cwd = os.getcwd()
            os.chdir(root)
            try:
                self.assertEqual(variables(checkEnvVarContract({}, {"app.py": {"content": None}})), ["CONTENT_VAR"])
                self.assertEqual(
                    variables(checkEnvVarContract({}, {"app.py": {"content": 'import os\nos.environ["C2"]\n'}})),
                    ["C2"],
                )
            finally:
                os.chdir(cwd)

    def test_none_content_reads_file_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text('import os\nos.environ["DISK_VAR"]\n', encoding="utf-8")
            cwd = os.getcwd()
            os.chdir(root)
            try:
                findings = checkEnvVarContract({}, {"app.py": None})
                self.assertEqual(variables(findings), ["DISK_VAR"])
                self.assertEqual(findings[0].path, "app.py")
                self.assertEqual(checkEnvVarContract({}, {"missing.py": None}), [])
                self.assertEqual(variables(checkEnvVarContract({}, {"app.py": "<file>"})), ["DISK_VAR"])
            finally:
                os.chdir(cwd)

    def test_directory_path_walks_scannable_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text('import os\nos.environ["WALKED"]\n', encoding="utf-8")
            (root / "web").mkdir()
            (root / "web" / "index.js").write_text("process.env.WEB_VAR;\n", encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "vendored.py").write_text('import os\nos.environ["VENDORED"]\n', encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "pkg").mkdir()
            (root / "node_modules" / "pkg" / "x.js").write_text("process.env.NPM_VAR;\n", encoding="utf-8")
            (root / "notes.txt").write_text('os.getenv("NOTES")\n', encoding="utf-8")
            findings = checkEnvVarContract({}, root)
            self.assertEqual(sorted(f.variable for f in findings), ["WALKED", "WEB_VAR"])
            self.assertEqual(sorted(f.path for f in findings), ["src/app.py", "web/index.js"])
            self.assertEqual(checkEnvVarContract({}, str(root)), findings)

    def test_directory_walk_does_not_follow_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            outside = Path(tmp) / "outside"
            (root / "src").mkdir(parents=True)
            outside.mkdir()
            (outside / "mod.py").write_text('import os\nos.environ["OUTSIDE"]\n', encoding="utf-8")
            os.symlink(outside / "mod.py", root / "src" / "link.py")
            os.symlink(outside, root / "linked")
            self.assertEqual(checkEnvVarContract({}, root), [])

    def test_directory_path_that_is_missing_or_a_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text('import os\nos.environ["X"]\n', encoding="utf-8")
            self.assertEqual(checkEnvVarContract({}, root / "missing"), [])
            self.assertEqual(checkEnvVarContract({}, root / "app.py"), [])


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_are_identical(self) -> None:
        contract = {"A": {}, "Z": {}, "M": {"required": False}}
        files = {
            "b.py": 'import os\nos.environ["Y"]\nos.getenv("X")\n',
            "a.py": 'import os\nos.getenv("A")\nos.environ["X"]\n',
        }
        first = checkEnvVarContract(contract, files)
        second = checkEnvVarContract(contract, dict(reversed(list(files.items()))))
        self.assertEqual(first, second)
        self.assertEqual(variables(first), ["X", "X", "Y", "Z"])
        self.assertEqual([f.path for f in first], ["a.py", "b.py", "b.py", ""])

    def test_findings_are_sorted_by_kind_variable_path_line_column(self) -> None:
        contract = {"UNUSED": {}}
        files = {
            "b.py": 'import os\nos.environ["SAME"]\n',
            "a.py": 'import os\n\nos.getenv("SAME")\nos.getenv("ALPHA")\nos.getenv("SAME")\n',
        }
        findings = checkEnvVarContract(contract, files)
        self.assertEqual(
            [(f.kind, f.variable, f.path, f.line, f.column) for f in findings],
            [
                (UNDECLARED_READ, "ALPHA", "a.py", 4, 11),
                (UNDECLARED_READ, "SAME", "a.py", 3, 11),
                (UNDECLARED_READ, "SAME", "a.py", 5, 11),
                (UNDECLARED_READ, "SAME", "b.py", 2, 12),
                (UNUSED_DECLARATION, "UNUSED", "", 0, 0),
            ],
        )

    def test_each_run_returns_a_fresh_list(self) -> None:
        files = {"app.py": 'import os\nos.environ["A"]\n'}
        first = checkEnvVarContract({}, files)
        first.clear()
        self.assertEqual(len(checkEnvVarContract({}, files)), 1)

    def test_messages_are_deterministic(self) -> None:
        files = {"app.py": PY}
        first = checkEnvVarContract({}, files)
        second = checkEnvVarContract({}, files)
        self.assertEqual([f.message for f in first], [f.message for f in second])


class TestContractValidation(unittest.TestCase):
    def test_accepts_list_tuple_and_set_contracts(self) -> None:
        files = {"app.py": PY}
        contract = [{"name": "PORT", "required": True}, {"name": "DEBUG", "required": False}]
        self.assertEqual(checkEnvVarContract(contract, files), [])
        self.assertEqual(checkEnvVarContract(tuple(contract), files), [])
        self.assertEqual(variables(checkEnvVarContract({"PORT"}, files)), ["DEBUG"])
        self.assertEqual(variables(checkEnvVarContract({"PORT", "DEBUG"}, files)), [])

    def test_accepts_generator(self) -> None:
        contract = (name for name in ["PORT", "DEBUG"])
        self.assertEqual(checkEnvVarContract(contract, {"app.py": PY}), [])

    def test_bare_string_contract_names_one_variable(self) -> None:
        self.assertEqual(variables(checkEnvVarContract("PORT", {"app.py": PY})), ["DEBUG"])
        self.assertEqual(variables(checkEnvVarContract("  PORT ", {"app.py": PY})), ["DEBUG"])

    def test_non_iterable_contract_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract(42, {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            checkEnvVarContract(None, {})  # type: ignore[arg-type]

    def test_bad_declaration_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract(["PORT", 3], {})  # type: ignore[list-item]

    def test_bad_name_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({1: {}}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            checkEnvVarContract([{"name": 3}], {})  # type: ignore[list-item]

    def test_empty_or_unusable_names_raise_value_error(self) -> None:
        for bad in ("", "   ", "HAS SPACE", "KEY=VALUE"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    checkEnvVarContract({bad: {}}, {})
                with self.assertRaises(ValueError):
                    checkEnvVarContract([bad], {})
        with self.assertRaises(ValueError):
            checkEnvVarContract([{"name": ""}], {})

    def test_declaration_mapping_without_name_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            checkEnvVarContract([{"required": True}], {})

    def test_non_boolean_required_raises_type_error(self) -> None:
        for required in ("yes", 1, []):
            with self.subTest(required=required):
                with self.assertRaises(TypeError):
                    checkEnvVarContract({"PORT": {"required": required}}, {})
                with self.assertRaises(TypeError):
                    checkEnvVarContract([{"name": "PORT", "required": required}], {})

    def test_none_required_means_required(self) -> None:
        findings = checkEnvVarContract({"PORT": {"required": None}}, {"app.py": "import os\n"})
        self.assertEqual(kinds(findings), [UNUSED_DECLARATION])

    def test_non_string_name_in_mapping_metadata_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkEnvVarContract({"PORT": {"name": 3}}, {})

    def test_mapping_bool_marks_required_or_optional(self) -> None:
        self.assertEqual(checkEnvVarContract({"PORT": False}, {"app.py": "import os\n"}), [])
        findings = checkEnvVarContract({"PORT": True}, {"app.py": "import os\n"})
        self.assertEqual(kinds(findings), [UNUSED_DECLARATION])

    def test_names_are_stripped(self) -> None:
        findings = checkEnvVarContract([{"name": " PORT "}], {"app.py": "import os\n"})
        self.assertEqual(variables(findings), ["PORT"])


if __name__ == "__main__":
    unittest.main()

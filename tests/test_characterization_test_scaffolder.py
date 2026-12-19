import ast
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.characterization_test_scaffolder import (
    KINDS,
    ParamSpec,
    PublicSymbol,
    boundary_values,
    discover_untested_symbols,
    generate_characterization_stub,
)

SOURCE = textwrap.dedent(
    """
    import os

    CONSTANT = 1


    def add(a: int, b: int = 2) -> int:
        return a + b


    async def fetch(url: str, *, retries: int = 3):
        return url


    def _helper():
        pass


    class Parser:
        def __init__(self, text: str, strict: bool = False):
            self.text = text

        def parse(self):
            return self.text


    class Marker:
        pass
    """
)


def names(symbols):
    return [(symbol.module, symbol.name) for symbol in symbols]


class DiscoverTest(unittest.TestCase):
    def test_no_tests_reports_every_public_symbol_in_source_order(self) -> None:
        symbols = discover_untested_symbols({"pkg.mod": SOURCE}, {})
        self.assertEqual(
            names(symbols),
            [("pkg.mod", "add"), ("pkg.mod", "fetch"), ("pkg.mod", "Parser"), ("pkg.mod", "Marker")],
        )
        self.assertEqual([symbol.kind for symbol in symbols], ["function", "async_function", "class", "class"])
        self.assertTrue(all(symbol.kind in KINDS for symbol in symbols))

    def test_function_details(self) -> None:
        add = discover_untested_symbols({"pkg.mod": SOURCE}, {})[0]
        self.assertEqual(add.lineno, 7)
        self.assertEqual(add.signature, "(a: int, b: int=2) -> int")
        self.assertEqual(
            add.params,
            (
                ParamSpec("a", "POSITIONAL_OR_KEYWORD", "int", None),
                ParamSpec("b", "POSITIONAL_OR_KEYWORD", "int", "2"),
            ),
        )
        self.assertTrue(add.params[0].required)
        self.assertFalse(add.params[1].required)

    def test_all_parameter_kinds(self) -> None:
        source = "def f(a, /, b, *args, c, d=1, **kw):\n    pass\n"
        (symbol,) = discover_untested_symbols({"m": source}, {})
        self.assertEqual(
            [(param.name, param.kind) for param in symbol.params],
            [
                ("a", "POSITIONAL_ONLY"),
                ("b", "POSITIONAL_OR_KEYWORD"),
                ("args", "VAR_POSITIONAL"),
                ("c", "KEYWORD_ONLY"),
                ("d", "KEYWORD_ONLY"),
                ("kw", "VAR_KEYWORD"),
            ],
        )
        self.assertEqual([param.required for param in symbol.params], [True, True, False, True, False, False])

    def test_class_signature_drops_receiver(self) -> None:
        symbols = discover_untested_symbols({"pkg.mod": SOURCE}, {})
        parser, marker = symbols[2], symbols[3]
        self.assertEqual(parser.signature, "(text: str, strict: bool=False)")
        self.assertEqual([param.name for param in parser.params], ["text", "strict"])
        self.assertIsNone(marker.signature)
        self.assertEqual(marker.params, ())

    def test_methods_and_nested_definitions_are_not_symbols(self) -> None:
        source = "def outer():\n    def inner():\n        pass\n\nclass A:\n    def method(self):\n        pass\n"
        self.assertEqual(names(discover_untested_symbols({"m": source}, {})), [("m", "outer"), ("m", "A")])

    def test_literal_dunder_all_restricts_public_names(self) -> None:
        source = "__all__ = ['b', '_c']\n\ndef a():\n    pass\n\ndef b():\n    pass\n\ndef _c():\n    pass\n"
        self.assertEqual(names(discover_untested_symbols({"m": source}, {})), [("m", "b"), ("m", "_c")])

    def test_non_literal_dunder_all_falls_back_to_underscore_rule(self) -> None:
        source = "__all__ = sorted(['a'])\n\ndef a():\n    pass\n\ndef b():\n    pass\n"
        self.assertEqual(names(discover_untested_symbols({"m": source}, {})), [("m", "a"), ("m", "b")])

    def test_redefinition_keeps_last_definition(self) -> None:
        source = "def f(a):\n    pass\n\ndef f(a, b):\n    pass\n"
        (symbol,) = discover_untested_symbols({"m": source}, {})
        self.assertEqual(symbol.lineno, 4)
        self.assertEqual(symbol.signature, "(a, b)")

    def test_from_import_covers_named_symbol_only(self) -> None:
        tests = {"tests/test_mod.py": "from pkg.mod import add\n\ndef test_add():\n    assert add(1) == 3\n"}
        self.assertNotIn(("pkg.mod", "add"), names(discover_untested_symbols({"pkg.mod": SOURCE}, tests)))
        self.assertIn(("pkg.mod", "fetch"), names(discover_untested_symbols({"pkg.mod": SOURCE}, tests)))

    def test_module_import_plus_reference_covers(self) -> None:
        tests = {
            "a.py": "import pkg.mod\n\ndef test_parser():\n    pkg.mod.Parser('x')\n",
            "b.py": "from pkg import mod\n\ndef test_marker():\n    mod.Marker()\n",
        }
        self.assertEqual(
            names(discover_untested_symbols({"pkg.mod": SOURCE}, tests)),
            [("pkg.mod", "add"), ("pkg.mod", "fetch")],
        )

    def test_star_import_plus_reference_covers(self) -> None:
        tests = {"t.py": "from pkg.mod import *\n\ndef test_add():\n    add(1)\n"}
        self.assertNotIn(("pkg.mod", "add"), names(discover_untested_symbols({"pkg.mod": SOURCE}, tests)))

    def test_reference_without_import_of_module_does_not_cover(self) -> None:
        src = {"a": "def run():\n    pass\n", "b": "def run():\n    pass\n"}
        tests = {"t.py": "import a\n\ndef test_run():\n    a.run()\n"}
        self.assertEqual(names(discover_untested_symbols(src, tests)), [("b", "run")])

    def test_relative_imports_are_ignored(self) -> None:
        tests = {"t.py": "from .mod import add\n"}
        self.assertIn(("pkg.mod", "add"), names(discover_untested_symbols({"pkg.mod": SOURCE}, tests)))

    def test_results_sorted_by_module_regardless_of_mapping_order(self) -> None:
        src = {"z": "def f():\n    pass\n", "a": "def g():\n    pass\n"}
        self.assertEqual(names(discover_untested_symbols(src, {})), [("a", "g"), ("z", "f")])

    def test_empty_inputs(self) -> None:
        self.assertEqual(discover_untested_symbols({}, {}), [])
        self.assertEqual(discover_untested_symbols({"m": ""}, {"t.py": ""}), [])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot parse source module 'm'"):
            discover_untested_symbols({"m": "def ("}, {})
        with self.assertRaisesRegex(ValueError, "cannot parse test module 't.py'"):
            discover_untested_symbols({"m": ""}, {"t.py": "def ("})
        with self.assertRaisesRegex(ValueError, "invalid module name"):
            discover_untested_symbols({"pkg/mod.py": ""}, {})
        with self.assertRaisesRegex(ValueError, "invalid module name"):
            discover_untested_symbols({"pkg.class": ""}, {})
        with self.assertRaises(TypeError):
            discover_untested_symbols({"m": b"def f(): pass"}, {})


class BoundaryValuesTest(unittest.TestCase):
    def test_scalars_and_containers(self) -> None:
        self.assertEqual(boundary_values("int"), ("0", "1", "-1"))
        self.assertEqual(boundary_values("float"), ("0.0", "1.0", "-1.0"))
        self.assertEqual(boundary_values("bool"), ("False", "True"))
        self.assertEqual(boundary_values("str"), ("''", "'a'"))
        self.assertEqual(boundary_values("bytes"), ("b''", "b'a'"))
        self.assertEqual(boundary_values("list[int]"), ("[]",))
        self.assertEqual(boundary_values("typing.Dict[str, int]"), ("{}",))

    def test_optional_and_unions(self) -> None:
        self.assertEqual(boundary_values("Optional[int]"), ("0", "1", "-1", "None"))
        self.assertEqual(boundary_values("str | None"), ("''", "'a'", "None"))
        self.assertEqual(boundary_values("Union[bool, str]"), ("False", "True", "''", "'a'"))
        self.assertEqual(boundary_values("Annotated[int, 'meta']"), ("0", "1", "-1"))

    def test_forward_references_and_unknowns(self) -> None:
        self.assertEqual(boundary_values("'int'"), ("0", "1", "-1"))
        self.assertEqual(boundary_values(None), ("None",))
        self.assertEqual(boundary_values("Widget"), ("None",))
        self.assertEqual(boundary_values("Widget | None"), ("None",))
        self.assertEqual(boundary_values("not valid ("), ("None",))


class GenerateStubTest(unittest.TestCase):
    def setUp(self) -> None:
        self.symbols = discover_untested_symbols({"pkg.mod": SOURCE}, {})

    def test_stub_is_valid_python_with_expected_tests(self) -> None:
        stub = generate_characterization_stub("pkg.mod", self.symbols)
        tree = ast.parse(stub)
        functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(
            functions,
            [
                "test_add_signature",
                "test_add_boundary_inputs",
                "test_fetch_signature",
                "test_fetch_boundary_inputs",
                "test_Parser_signature",
                "test_Parser_boundary_inputs",
                "test_Marker_signature",
            ],
        )
        self.assertIn("import asyncio\nimport inspect\n\nimport pytest\n\nimport pkg.mod as subject\n", stub)
        self.assertIn("asyncio.run(subject.fetch(*args, **kwargs))", stub)
        self.assertIn("assert inspect.isclass(subject.Marker)", stub)
        self.assertIn("# Pinned: add(a: int, b: int=2) -> int", stub)
        self.assertTrue(stub.endswith("\n"))

    def test_boundary_cases_vary_one_parameter_at_a_time(self) -> None:
        symbol = PublicSymbol(
            "m",
            "f",
            "function",
            1,
            (
                ParamSpec("n", "POSITIONAL_OR_KEYWORD", "int"),
                ParamSpec("flag", "KEYWORD_ONLY", "bool"),
                ParamSpec("opt", "POSITIONAL_OR_KEYWORD", "int", "0"),
            ),
            "(n: int, opt: int=0, *, flag: bool)",
        )
        stub = generate_characterization_stub("m", [symbol])
        self.assertIn(
            "    [\n"
            "        ((0,), {'flag': False}, ...),\n"
            "        ((1,), {'flag': False}, ...),\n"
            "        ((-1,), {'flag': False}, ...),\n"
            "        ((0,), {'flag': True}, ...),\n"
            "    ],\n",
            stub,
        )

    def test_no_required_parameters_yields_single_empty_case(self) -> None:
        symbol = PublicSymbol("m", "f", "function", 1, (), "()")
        stub = generate_characterization_stub("m", [symbol])
        self.assertIn("        ((), {}, ...),\n", stub)
        self.assertIn("    assert params == []\n", stub)
        self.assertNotIn("asyncio", stub)

    def test_output_is_deterministic_and_order_independent(self) -> None:
        forward = generate_characterization_stub("pkg.mod", self.symbols)
        backward = generate_characterization_stub("pkg.mod", reversed(self.symbols))
        duplicated = generate_characterization_stub("pkg.mod", self.symbols + self.symbols)
        self.assertEqual(forward, backward)
        self.assertEqual(forward, duplicated)

    def test_empty_symbols_yield_docstring_only(self) -> None:
        stub = generate_characterization_stub("pkg.mod", [])
        tree = ast.parse(stub)
        self.assertEqual(len(tree.body), 1)
        self.assertIn("``pkg.mod``", ast.get_docstring(tree))

    def test_class_without_init_needs_no_pytest_import(self) -> None:
        stub = generate_characterization_stub("m", [PublicSymbol("m", "Marker", "class", 1)])
        self.assertNotIn("import pytest", stub)
        self.assertIn("import inspect\n\nimport m as subject\n", stub)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid module name"):
            generate_characterization_stub("pkg..mod", [])
        with self.assertRaisesRegex(ValueError, "belongs to 'other'"):
            generate_characterization_stub("pkg.mod", [PublicSymbol("other", "f", "function", 1, (), "()")])
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            generate_characterization_stub("m", [PublicSymbol("m", "f", "method", 1, (), "()")])


class GeneratedStubRunsTest(unittest.TestCase):
    module_name = "ctscaffold_sample_module"

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        Path(tmp.name, f"{self.module_name}.py").write_text(SOURCE, encoding="utf-8")
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        self.addCleanup(sys.modules.pop, self.module_name, None)

    def test_signature_tests_pass_against_the_real_module(self) -> None:
        symbols = discover_untested_symbols({self.module_name: SOURCE}, {})
        namespace: dict = {}
        exec(compile(generate_characterization_stub(self.module_name, symbols), "stub.py", "exec"), namespace)
        signature_tests = sorted(name for name in namespace if name.endswith("_signature"))
        self.assertEqual(len(signature_tests), 4)
        for name in signature_tests:
            namespace[name]()

    def test_signature_test_detects_a_changed_signature(self) -> None:
        symbol = PublicSymbol(
            self.module_name, "add", "function", 7, (ParamSpec("a", "POSITIONAL_OR_KEYWORD", "int"),), "(a: int)"
        )
        namespace: dict = {}
        exec(compile(generate_characterization_stub(self.module_name, [symbol]), "stub.py", "exec"), namespace)
        with self.assertRaises(AssertionError):
            namespace["test_add_signature"]()


if __name__ == "__main__":
    unittest.main()

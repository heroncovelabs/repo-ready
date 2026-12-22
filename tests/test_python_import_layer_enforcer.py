import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.python_import_layer_enforcer import (
    REPORT_SIGNATURE,
    ImportLayerError,
    ImportRef,
    Layer,
    LayerPolicy,
    LayerViolation,
    check_source,
    check_tree,
    extract_imports,
    format_report,
    module_name_for_path,
    validate_module_name,
)


def _policy() -> LayerPolicy:
    # Public repo connectors may use the SDK; server internals stay in the private repo.
    return LayerPolicy(
        (
            Layer("connector", ("connectors",), may_import=("sdk",)),
            Layer("sdk", ("sdk",)),
            Layer("server", ("server",), may_import=("sdk", "server_internal")),
            Layer("server_internal", ("server.internal",)),
        )
    )


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class TestLayerValidation(unittest.TestCase):
    def test_layer_normalizes_fields(self) -> None:
        layer = Layer("connector", ("b", "a", "b"), may_import=("sdk", "sdk"))
        self.assertEqual(layer.modules, ("a", "b"))
        self.assertEqual(layer.may_import, ("sdk",))

    def test_layer_rejects_bad_input(self) -> None:
        cases = [
            lambda: Layer("", ("a",)),
            lambda: Layer("x", ()),
            lambda: Layer("x", "connectors"),
            lambda: Layer("x", ("not-a-module",)),
            lambda: Layer("x", ("a..b",)),
            lambda: Layer("x", ("a",), may_import=("",)),
            lambda: Layer("x", 42),  # type: ignore[arg-type]
        ]
        for build in cases:
            with self.assertRaises(ImportLayerError):
                build()

    def test_policy_rejects_duplicates_and_unknown_layers(self) -> None:
        with self.assertRaisesRegex(ImportLayerError, "duplicate layer"):
            LayerPolicy((Layer("a", ("x",)), Layer("a", ("y",))))
        with self.assertRaisesRegex(ImportLayerError, "claimed by layers"):
            LayerPolicy((Layer("a", ("x",)), Layer("b", ("x",))))
        with self.assertRaisesRegex(ImportLayerError, "unknown layer"):
            LayerPolicy((Layer("a", ("x",), may_import=("ghost",)),))
        with self.assertRaisesRegex(ImportLayerError, "expected Layer"):
            LayerPolicy(("a",))  # type: ignore[arg-type]

    def test_layer_of_uses_longest_prefix(self) -> None:
        policy = _policy()
        self.assertEqual(policy.layer_of("server.internal.ledger").name, "server_internal")
        self.assertEqual(policy.layer_of("server.internal").name, "server_internal")
        self.assertEqual(policy.layer_of("server.api").name, "server")
        self.assertIsNone(policy.layer_of("serverless"))
        self.assertIsNone(policy.layer_of("json"))

    def test_policy_order_is_canonical(self) -> None:
        layers = (Layer("b", ("y",)), Layer("a", ("x",)))
        self.assertEqual(LayerPolicy(layers), LayerPolicy(tuple(reversed(layers))))


class TestModuleNames(unittest.TestCase):
    def test_validate_module_name(self) -> None:
        self.assertEqual(validate_module_name("a.b_c"), "a.b_c")
        for bad in ("", ".a", "a.", "1a", "a-b", None):
            with self.assertRaises(ImportLayerError):
                validate_module_name(bad)  # type: ignore[arg-type]

    def test_module_name_for_path(self) -> None:
        self.assertEqual(module_name_for_path("connectors/git.py"), ("connectors.git", False))
        self.assertEqual(module_name_for_path("connectors/__init__.py"), ("connectors", True))
        for bad in ("/abs/x.py", "notes.txt", "__init__.py", "my-pkg/x.py"):
            with self.assertRaises(ImportLayerError):
                module_name_for_path(bad)


class TestExtractImports(unittest.TestCase):
    def test_absolute_and_from_imports(self) -> None:
        source = _src(
            """
            import os, sdk.client as client
            from server import internal
            from server.api import *
            """
        )
        refs = extract_imports(source, "connectors.git")
        self.assertEqual(
            refs,
            (
                ImportRef(1, 0, "os"),
                ImportRef(1, 0, "sdk.client"),
                ImportRef(2, 0, "server.internal"),
                ImportRef(3, 0, "server.api"),
            ),
        )

    def test_relative_imports_resolve(self) -> None:
        source = _src(
            """
            from . import sibling
            from .. import sdk_shim
            from ..core.util import helper
            """
        )
        modules = [ref.module for ref in extract_imports(source, "pkg.sub.mod")]
        self.assertEqual(
            modules, ["pkg.sub.sibling", "pkg.sdk_shim", "pkg.core.util.helper"]
        )

    def test_relative_imports_from_package_init(self) -> None:
        refs = extract_imports("from . import child\n", "pkg.sub", is_package=True)
        self.assertEqual([ref.module for ref in refs], ["pkg.sub.child"])

    def test_relative_import_above_top_level_raises(self) -> None:
        with self.assertRaisesRegex(ImportLayerError, "climbs above"):
            extract_imports("from . import x\n", "toplevel")
        with self.assertRaisesRegex(ImportLayerError, "climbs above"):
            extract_imports("from ... import x\n", "pkg.mod")

    def test_nested_and_type_checking_imports_are_found(self) -> None:
        source = _src(
            """
            from typing import TYPE_CHECKING
            if TYPE_CHECKING:
                import server.models

            def run():
                import server.internal.ledger
            """
        )
        modules = {ref.module for ref in extract_imports(source, "connectors.git")}
        self.assertIn("server.models", modules)
        self.assertIn("server.internal.ledger", modules)

    def test_invalid_input(self) -> None:
        with self.assertRaisesRegex(ImportLayerError, "cannot parse"):
            extract_imports("import (\n", "connectors.git")
        with self.assertRaises(ImportLayerError):
            extract_imports(b"import os\n", "connectors.git")  # type: ignore[arg-type]
        with self.assertRaises(ImportLayerError):
            extract_imports("import os\n", "bad-name")

    def test_empty_source(self) -> None:
        self.assertEqual(extract_imports("", "connectors.git"), ())


class TestCheckSource(unittest.TestCase):
    def test_connector_importing_server_is_rejected(self) -> None:
        source = _src(
            """
            import json
            import sdk.client
            from server.internal import ledger
            """
        )
        violations = check_source(source, "connectors.git", _policy(), path="connectors/git.py")
        self.assertEqual(
            violations,
            (
                LayerViolation(
                    "connectors/git.py",
                    3,
                    0,
                    "connectors.git",
                    "server.internal.ledger",
                    "connector",
                    "server_internal",
                ),
            ),
        )

    def test_from_import_of_narrower_submodule_is_caught(self) -> None:
        policy = LayerPolicy(
            (
                Layer("server", ("server",)),
                Layer("server_internal", ("server.internal",)),
                Layer("sdk", ("sdk",), may_import=("server",)),
            )
        )
        violations = check_source("from server import internal, api\n", "sdk.x", policy)
        self.assertEqual([v.imported for v in violations], ["server.internal"])

    def test_allowed_and_same_layer_imports_pass(self) -> None:
        source = "import sdk.client\nfrom connectors import base\nfrom . import util\n"
        self.assertEqual(check_source(source, "connectors.git", _policy()), ())
        self.assertEqual(
            check_source("import server.internal.ledger\n", "server.api", _policy()), ()
        )

    def test_dependencies_are_not_transitive_or_symmetric(self) -> None:
        # The server may import its internals, but the SDK may import neither.
        violations = check_source("import server\nimport server.internal\n", "sdk.core", _policy())
        self.assertEqual(
            [(v.imported, v.imported_layer) for v in violations],
            [("server", "server"), ("server.internal", "server_internal")],
        )

    def test_unlayered_importer_is_ignored(self) -> None:
        self.assertEqual(check_source("import server.internal\n", "scripts.tool", _policy()), ())

    def test_relative_import_crossing_layers(self) -> None:
        policy = LayerPolicy(
            (
                Layer("public", ("app.public",)),
                Layer("private", ("app.private",)),
            )
        )
        violations = check_source("from ..private import secrets\n", "app.public.api", policy)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].imported, "app.private.secrets")

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(ImportLayerError, "expected LayerPolicy"):
            check_source("import os\n", "a", object())  # type: ignore[arg-type]

    def test_output_is_deterministic(self) -> None:
        source = "import server.b\nimport server.a\nfrom server import c, a\n"
        first = check_source(source, "connectors.git", _policy())
        second = check_source(source, "connectors.git", _policy())
        self.assertEqual(first, second)
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            [v.imported for v in first], ["server.b", "server.a", "server.a", "server.c"]
        )


class TestCheckTree(unittest.TestCase):
    def test_walks_source_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "connectors/__init__.py": "from server import internal\n",
                "connectors/git.py": "import sdk\nimport server.api\n",
                "sdk/__init__.py": "",
                "server/api.py": "from .internal import ledger\n",
                "server/internal/ledger.py": "import json\n",
                "scripts/not-a-module.py": "import server\n",
            }
            for name, content in files.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            violations = check_tree(root, _policy())

        self.assertEqual(
            [(v.path, v.imported) for v in violations],
            [
                ("connectors/__init__.py", "server.internal"),
                ("connectors/git.py", "server.api"),
            ],
        )

    def test_missing_root_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ImportLayerError, "not a directory"):
                check_tree(Path(tmp) / "missing", _policy())


class TestFormatReport(unittest.TestCase):
    def test_clean_report(self) -> None:
        report = format_report(())
        self.assertIn("no forbidden cross-layer imports", report)
        self.assertTrue(report.endswith(f"-- {REPORT_SIGNATURE}\n"))
        self.assertEqual(REPORT_SIGNATURE, "The Ormas team")

    def test_report_lists_sorted_violations(self) -> None:
        violations = check_source(
            "import server.b\nimport server.a\n", "connectors.git", _policy(), path="c.py"
        )
        report = format_report(reversed(violations))
        lines = report.splitlines()
        self.assertEqual(lines[0], "Import layers: 2 forbidden cross-layer import(s):")
        self.assertIn("c.py:1:0: connectors.git (connector) imports server.b (server)", lines[1])
        self.assertIn("c.py:2:0", lines[2])
        self.assertEqual(lines[-1], "-- The Ormas team")


if __name__ == "__main__":
    unittest.main()

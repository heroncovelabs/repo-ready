import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.service_boundary_extractor import BoundaryEdge, extract_service_boundaries

DEFAULT_ROOTS = ("billing", "payments", "platform")


class BoundaryExtractorTestCase(unittest.TestCase):
    """Fixture tree with three declared roots and helpers to write files."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.files: list[Path] = []

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        self.files.append(path)
        return path

    def extract(self, roots: tuple[str, ...] = DEFAULT_ROOTS) -> list[BoundaryEdge]:
        return extract_service_boundaries(self.files, roots=roots)

    def triples(self, roots: tuple[str, ...] = DEFAULT_ROOTS) -> list[tuple[str, str, bool]]:
        return [(edge.source_module, edge.target_module, edge.crosses_boundary) for edge in self.extract(roots)]

    def in_tree_cwd(self) -> None:
        previous = os.getcwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.root)


class TestHappyPath(BoundaryExtractorTestCase):
    def test_cross_boundary_import_is_flagged(self) -> None:
        self.write("src/billing/api/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "")
        self.assertEqual(
            self.extract(),
            [
                BoundaryEdge(
                    source_module="billing.api.routes",
                    target_module="payments",
                    source_path=str(self.root / "src/billing/api/routes.py"),
                    source_group="billing",
                    target_group="payments",
                    crosses_boundary=True,
                ),
                BoundaryEdge(
                    source_module="billing.api.routes",
                    target_module="payments.charge",
                    source_path=str(self.root / "src/billing/api/routes.py"),
                    source_group="billing",
                    target_group="payments",
                    crosses_boundary=True,
                ),
            ],
        )

    def test_same_group_imports_do_not_cross_boundary(self) -> None:
        self.write("src/billing/api/routes.py", "from billing.core import invoice\n")
        self.write("src/billing/core.py", "from billing import api\n")
        self.assertIn(("billing.api.routes", "billing.core", False), self.triples())
        self.assertIn(("billing.api.routes", "billing.core.invoice", False), self.triples())
        self.assertIn(("billing.core", "billing.api", False), self.triples())
        self.assertFalse(any(edge.crosses_boundary for edge in self.extract()))

    def test_import_statement_yields_each_module_prefix(self) -> None:
        self.write("src/billing/routes.py", "import payments.gateway\n")
        self.write("src/payments/gateway.py", "")
        self.assertEqual(
            self.triples(),
            [
                ("billing.routes", "payments", True),
                ("billing.routes", "payments.gateway", True),
            ],
        )

    def test_dotted_module_import_keeps_full_target(self) -> None:
        self.write("src/payments/worker.py", "import platform.auth.session\n")
        self.assertEqual(
            self.triples(),
            [
                ("payments.worker", "platform", True),
                ("payments.worker", "platform.auth", True),
                ("payments.worker", "platform.auth.session", True),
            ],
        )

    def test_multiple_import_aliases_in_one_statement(self) -> None:
        self.write("src/billing/routes.py", "import payments.charge, platform.auth\n")
        self.assertEqual(
            self.triples(),
            [
                ("billing.routes", "payments", True),
                ("billing.routes", "payments.charge", True),
                ("billing.routes", "platform", True),
                ("billing.routes", "platform.auth", True),
            ],
        )

    def test_sorted_output_is_independent_of_input_order(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "from platform import auth\n")
        self.write("src/platform/auth.py", "from billing import routes\n")
        forward = self.extract()
        reversed_files = extract_service_boundaries(reversed(self.files), roots=DEFAULT_ROOTS)
        self.assertEqual(forward, reversed_files)
        keys = [(edge.source_path, edge.source_module, edge.target_module) for edge in forward]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(forward), len(set(forward)))

    def test_duplicate_imports_collapse_to_one_edge(self) -> None:
        self.write(
            "src/billing/routes.py",
            "import payments\nimport payments\nfrom payments import charge\nimport payments.charge\n",
        )
        self.write("src/payments/charge.py", "")
        self.assertEqual(
            self.triples(),
            [
                ("billing.routes", "payments", True),
                ("billing.routes", "payments.charge", True),
            ],
        )

    def test_source_only_records_its_own_file(self) -> None:
        route = self.write("src/billing/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "from billing import routes\n")
        edges = self.extract()
        by_source = {(edge.source_module, edge.target_module): edge for edge in edges}
        self.assertEqual(by_source[("billing.routes", "payments.charge")].source_path, str(route))
        self.assertEqual(by_source[("payments.charge", "billing.routes")].source_group, "payments")
        self.assertEqual(by_source[("payments.charge", "billing.routes")].target_group, "billing")

    def test_empty_file_list_returns_empty_list(self) -> None:
        self.assertEqual(extract_service_boundaries([], roots=("billing",)), [])
        self.assertEqual(extract_service_boundaries([], roots=()), [])

    def test_file_without_imports_has_no_edges(self) -> None:
        self.write("src/billing/routes.py", "x = 1\n\ndef f(y):\n    return y\n")
        self.assertEqual(self.extract(), [])


class TestNestedRoots(BoundaryExtractorTestCase):
    def test_longest_root_wins_group(self) -> None:
        self.write("src/billing/api/routes.py", "from billing.core import ledger\n")
        self.write("src/billing/core.py", "from billing.api import routes\n")
        edges = self.extract(roots=("billing", "billing.api"))
        by_pair = {(edge.source_module, edge.target_module): edge for edge in edges}
        out = by_pair[("billing.api.routes", "billing.core")]
        self.assertEqual((out.source_group, out.target_group, out.crosses_boundary), ("billing.api", "billing", True))
        back = by_pair[("billing.core", "billing.api")]
        self.assertEqual((back.source_group, back.target_group, back.crosses_boundary), ("billing", "billing.api", True))

    def test_nested_root_package_itself_belongs_to_nested_root(self) -> None:
        self.write("src/billing/api/__init__.py", "from billing import core\n")
        edges = self.extract(roots=("billing", "billing.api"))
        self.assertEqual(edges[0].source_module, "billing.api")
        self.assertEqual(edges[0].source_group, "billing.api")
        self.assertEqual(edges[0].target_group, "billing")
        self.assertTrue(edges[0].crosses_boundary)

    def test_exact_root_module_is_grouped_under_that_root(self) -> None:
        self.write("src/platform.py", "from billing import core\n")
        edges = self.extract(roots=("billing", "platform"))
        self.assertEqual(edges[0].source_group, "platform")
        self.assertEqual(edges[0].target_group, "billing")
        self.assertTrue(edges[0].crosses_boundary)

    def test_undeclared_module_is_grouped_by_first_segment(self) -> None:
        self.write("src/billing/routes.py", "import vendor.lib\nimport vendor.other\n")
        edges = self.extract(roots=("billing",))
        self.assertEqual(
            [(e.target_module, e.target_group, e.crosses_boundary) for e in edges],
            [("vendor", "vendor", True), ("vendor.lib", "vendor", True), ("vendor.other", "vendor", True)],
        )

    def test_same_first_segment_outside_root_does_not_cross(self) -> None:
        self.write("src/billing/routes.py", "import billing.extra\n")
        edges = self.extract(roots=("billing.api",))
        self.assertEqual(edges[0].source_group, "billing")
        self.assertEqual(edges[0].target_group, "billing")
        self.assertFalse(edges[0].crosses_boundary)


class TestRelativeImports(BoundaryExtractorTestCase):
    def test_from_dot_in_package(self) -> None:
        self.write("src/billing/api/__init__.py", "from . import routes\n")
        self.write("src/billing/api/routes.py", "")
        self.assertEqual(self.triples(), [("billing.api", "billing.api.routes", False)])

    def test_from_dot_in_module_resolves_to_its_package(self) -> None:
        self.write("src/billing/api/routes.py", "from . import helpers\n")
        self.assertEqual(self.triples(), [("billing.api.routes", "billing.api.helpers", False)])

    def test_from_dot_module_import(self) -> None:
        self.write("src/billing/api/routes.py", "from .core import handler\n")
        self.assertEqual(
            self.triples(),
            [
                ("billing.api.routes", "billing.api.core", False),
                ("billing.api.routes", "billing.api.core.handler", False),
            ],
        )

    def test_from_parent_climbs_one_level(self) -> None:
        self.write("src/billing/api/routes.py", "from .. import core\n")
        self.assertEqual(self.triples(), [("billing.api.routes", "billing.core", False)])

    def test_relative_import_climbing_past_top_package_is_ignored(self) -> None:
        self.write("src/billing/api/routes.py", "from ... import payments\nfrom .... import util\n")
        self.assertEqual(self.triples(), [])

    def test_relative_import_in_top_level_module_is_ignored(self) -> None:
        self.write("src/billing.py", "from . import payments\n")
        self.assertEqual(self.triples(), [])

    def test_relative_import_in_top_level_package(self) -> None:
        self.write("src/billing/__init__.py", "from . import api\n")
        self.assertEqual(self.triples(), [("billing", "billing.api", False)])

    def test_relative_star_import_yields_only_the_module(self) -> None:
        self.write("src/billing/api/__init__.py", "from .core import *\n")
        self.assertEqual(self.triples(), [("billing.api", "billing.api.core", False)])


class TestModuleLevelOnly(BoundaryExtractorTestCase):
    def test_function_and_class_body_imports_are_ignored(self) -> None:
        self.write(
            "src/billing/routes.py",
            """\
            def f():
                import payments.charge
                from platform import auth

                def inner():
                    import vendor.deep

            async def g():
                from payments import gateway

            class C:
                import payments.charge
                from platform import auth

                def method(self):
                    from payments import gateway
            """,
        )
        self.assertEqual(self.triples(), [])

    def test_lambda_body_import_is_ignored(self) -> None:
        self.write("src/billing/routes.py", "f = lambda: __import__('payments')\n")
        self.assertEqual(self.triples(), [])

    def test_import_in_module_level_if_branches(self) -> None:
        self.write(
            "src/billing/routes.py",
            """\
            if True:
                from payments import charge
            else:
                from platform import auth
            """,
        )
        self.assertEqual(
            self.triples(),
            [
                ("billing.routes", "payments", True),
                ("billing.routes", "payments.charge", True),
                ("billing.routes", "platform", True),
                ("billing.routes", "platform.auth", True),
            ],
        )

    def test_import_in_module_level_try_except_finally(self) -> None:
        self.write(
            "src/billing/routes.py",
            """\
            try:
                import payments.charge
            except ImportError:
                from platform import auth
            finally:
                import vendor.cleanup
            """,
        )
        self.assertEqual(
            [target for _, target, _ in self.triples()],
            ["payments", "payments.charge", "platform", "platform.auth", "vendor", "vendor.cleanup"],
        )

    def test_import_in_module_level_with_and_match(self) -> None:
        self.write(
            "src/billing/routes.py",
            """\
            with open("x") as handle:
                import payments.charge

            match 1:
                case 1:
                    from platform import auth
                case _:
                    import vendor.other
            """,
        )
        self.assertEqual(
            [target for _, target, _ in self.triples()],
            ["payments", "payments.charge", "platform", "platform.auth", "vendor", "vendor.other"],
        )

    def test_nested_compound_blocks_are_descended_but_defs_are_not(self) -> None:
        self.write(
            "src/billing/routes.py",
            """\
            if True:
                if True:
                    import payments.charge
                def hidden():
                    import vendor.deep
            """,
        )
        self.assertEqual(
            self.triples(),
            [("billing.routes", "payments", True), ("billing.routes", "payments.charge", True)],
        )

    def test_star_import_yields_only_the_module(self) -> None:
        self.write("src/billing/routes.py", "from payments.charge import *\n")
        self.assertEqual(self.triples(), [("billing.routes", "payments.charge", True)])


class TestPathMapping(BoundaryExtractorTestCase):
    def test_init_py_names_its_package(self) -> None:
        self.write("src/billing/api/__init__.py", "from payments import charge\n")
        self.assertEqual(self.extract()[0].source_module, "billing.api")

    def test_package_can_import_its_own_subpackage(self) -> None:
        self.write("src/billing/__init__.py", "from billing.api import routes\n")
        self.assertEqual(
            self.triples(),
            [
                ("billing", "billing.api", False),
                ("billing", "billing.api.routes", False),
            ],
        )

    def test_self_import_is_dropped(self) -> None:
        self.write("src/billing/routes.py", "import billing.routes\nfrom billing.routes import helper\n")
        self.assertEqual(
            self.triples(),
            [("billing.routes", "billing", False), ("billing.routes", "billing.routes.helper", False)],
        )

    def test_hyphenated_path_components_become_underscores(self) -> None:
        self.write("src/billing/order-api.py", "from payments import charge\n")
        self.assertEqual(self.triples()[0][0], "billing.order_api")

    def test_dotted_file_stem_splits_into_packages(self) -> None:
        self.write("src/billing/api.py", "from payments import charge\n")
        self.assertEqual(self.extract()[0].source_module, "billing.api")

    def test_dotted_file_stem_under_a_name_root(self) -> None:
        self.write("src/billing.core.py", "from payments import charge\n")
        self.assertEqual(self.triples()[0][0], "billing.core")
        self.assertTrue(self.triples()[0][2])

    def test_leading_lib_directory_is_dropped(self) -> None:
        self.write("lib/payments/charge.py", "from billing import routes\n")
        self.assertEqual(
            self.triples(),
            [("payments.charge", "billing", True), ("payments.charge", "billing.routes", True)],
        )

    def test_working_directory_relative_paths(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "")
        self.in_tree_cwd()
        edges = extract_service_boundaries(
            ["src/billing/routes.py", "src/payments/charge.py"], roots=("billing", "payments")
        )
        self.assertEqual(
            [(edge.source_module, edge.target_module) for edge in edges],
            [("billing.routes", "payments"), ("billing.routes", "payments.charge")],
        )
        self.assertEqual(edges[0].source_path, "src/billing/routes.py")

    def test_absolute_paths_under_one_tree_match_relative_paths(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "")
        self.in_tree_cwd()
        relative = extract_service_boundaries(
            ["src/billing/routes.py", "src/payments/charge.py"], roots=("billing", "payments")
        )
        absolute = self.extract(roots=("billing", "payments"))
        self.assertEqual(
            [(e.source_module, e.target_module, e.crosses_boundary) for e in relative],
            [(e.source_module, e.target_module, e.crosses_boundary) for e in absolute],
        )

    def test_tree_without_shared_src_prefix(self) -> None:
        self.write("billing/routes.py", "from payments import charge\n")
        self.write("payments/charge.py", "")
        self.assertEqual(
            self.triples(),
            [("billing.routes", "payments", True), ("billing.routes", "payments.charge", True)],
        )

    def test_windows_separators_are_normalized(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        self.write("src/payments/charge.py", "")
        self.in_tree_cwd()
        edges = extract_service_boundaries(
            ["src\\billing\\routes.py", "src\\payments\\charge.py"], roots=("billing", "payments")
        )
        self.assertEqual(edges[0].source_module, "billing.routes")
        self.assertEqual(edges[0].source_path, "src/billing/routes.py")

    def test_path_objects_are_accepted(self) -> None:
        path = self.write("src/billing/routes.py", "from payments import charge\n")
        edges = extract_service_boundaries([path], roots=("billing", "payments"))
        self.assertEqual(edges[0].source_module, "billing.routes")

    def test_root_order_duplicates_and_leading_dots_do_not_matter(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        first = self.extract(roots=("billing", "payments"))
        second = extract_service_boundaries(
            self.files, roots=("payments", "billing", "payments", ".billing", "billing/")
        )
        self.assertEqual(first, second)

    def test_two_argument_form_requires_keyword_roots(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        with self.assertRaises(TypeError):
            extract_service_boundaries(self.files, ("billing",))  # type: ignore[misc]

    def test_no_roots_means_top_level_packages_are_groups(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\nimport billing.core\n")
        edges = self.extract(roots=())
        self.assertEqual(
            [(e.target_module, e.crosses_boundary) for e in edges],
            [("billing", False), ("billing.core", False), ("payments", True), ("payments.charge", True)],
        )


class TestErrors(BoundaryExtractorTestCase):
    def test_missing_file_raises_value_error_naming_path(self) -> None:
        missing = self.root / "src/billing/missing.py"
        with self.assertRaises(ValueError) as caught:
            extract_service_boundaries([missing], roots=("billing",))
        self.assertIn("missing.py", str(caught.exception))

    def test_syntax_error_raises_value_error_naming_only_path(self) -> None:
        self.write("src/billing/broken.py", "def broken(:\n    SECRET = 1\n")
        with self.assertRaises(ValueError) as caught:
            self.extract()
        self.assertIn("broken.py", str(caught.exception))
        self.assertNotIn("def broken", str(caught.exception))
        self.assertNotIn("SECRET", str(caught.exception))

    def test_invalid_utf8_raises_value_error_names_only_path(self) -> None:
        path = self.root / "src/billing/secret.py"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"SECRET_TOKEN = 1\n\xff\xfe")
        self.files.append(path)
        with self.assertRaises(ValueError) as caught:
            self.extract()
        self.assertIn("secret.py", str(caught.exception))
        self.assertNotIn("SECRET_TOKEN", str(caught.exception))

    def test_directory_path_is_rejected(self) -> None:
        directory = self.root / "src/billing"
        directory.mkdir(parents=True)
        with self.assertRaises(ValueError):
            extract_service_boundaries([directory], roots=("billing",))

    def test_non_python_extension_is_rejected(self) -> None:
        self.write("src/billing/routes.txt", "")
        with self.assertRaises(ValueError):
            self.extract()

    def test_bare_py_file_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_service_boundaries(["src/billing/.py"], roots=("billing",))

    def test_blank_path_is_rejected(self) -> None:
        for bad in ("", "   ", "\n"):
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    extract_service_boundaries([bad], roots=("billing",))

    def test_bytes_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_service_boundaries([b"src/billing/routes.py"], roots=("billing",))

    def test_non_identifier_module_name_is_rejected(self) -> None:
        self.write("src/billing/bad name.py", "")
        with self.assertRaises(ValueError):
            self.extract()

    def test_non_string_root_is_rejected(self) -> None:
        self.write("src/billing/routes.py", "")
        with self.assertRaises(ValueError):
            extract_service_boundaries(self.files, roots=(1,))  # type: ignore[arg-type]

    def test_blank_root_is_rejected(self) -> None:
        self.write("src/billing/routes.py", "")
        for bad in ("", "  ", ".", "/"):
            with self.subTest(root=bad):
                with self.assertRaises(ValueError):
                    extract_service_boundaries(self.files, roots=(bad,))

    def test_invalid_root_is_rejected(self) -> None:
        self.write("src/billing/routes.py", "")
        for bad in ("billing..api", "billing.api-", "1billing", "billing api"):
            with self.subTest(root=bad):
                with self.assertRaises(ValueError):
                    extract_service_boundaries(self.files, roots=(bad,))

    def test_string_roots_are_rejected_as_a_string_not_iterated(self) -> None:
        self.write("src/billing/routes.py", "")
        with self.assertRaises(ValueError):
            extract_service_boundaries(self.files, roots="billing")  # type: ignore[arg-type]

    def test_dotdot_path_is_rejected(self) -> None:
        self.write("src/billing/routes.py", "")
        with self.assertRaises(ValueError):
            extract_service_boundaries(
                [self.root / "src/billing/../billing/routes.py"], roots=("billing",)
            )


class TestBoundaryEdge(BoundaryExtractorTestCase):
    def test_edge_is_frozen_and_hashable(self) -> None:
        edge = BoundaryEdge("a.b", "c.d", "src/a/b.py", "a", "c", True)
        with self.assertRaises(Exception):
            edge.source_module = "x"  # type: ignore[misc]
        self.assertEqual(len({edge, BoundaryEdge("a.b", "c.d", "src/a/b.py", "a", "c", True)}), 1)

    def test_edges_compare_equal_across_calls(self) -> None:
        self.write("src/billing/routes.py", "from payments import charge\n")
        self.assertEqual(self.extract(), self.extract())


if __name__ == "__main__":
    unittest.main()

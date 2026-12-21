import json
import unittest
from types import MappingProxyType

from repo_ready.ontology_entity_extractor import (
    EDGE_KINDS,
    NODE_KINDS,
    SCHEMA_VERSION,
    Edge,
    Entity,
    EntityGraph,
    extract_entities,
)

SOURCES = {
    "src/shop/__init__.py": "from .models import Order\n",
    "src/shop/models.py": (
        "import json\n"
        "\n"
        "class Base:\n"
        "    def save(self):\n"
        "        pass\n"
        "\n"
        "    def _dirty(self):\n"
        "        pass\n"
        "\n"
        "    def __repr__(self):\n"
        "        return 'Base'\n"
        "\n"
        "class Order(Base):\n"
        "    async def total(self):\n"
        "        return 0\n"
        "\n"
        "class _Cache:\n"
        "    def get(self):\n"
        "        pass\n"
        "\n"
        "def load(raw):\n"
        "    return json.loads(raw)\n"
        "\n"
        "def _helper():\n"
        "    pass\n"
    ),
    "src/shop/billing.py": (
        "from shop import models as m\n"
        "from shop.models import Order as O\n"
        "\n"
        "class Invoice(O):\n"
        "    pass\n"
        "\n"
        "class Refund(m.Base):\n"
        "    pass\n"
        "\n"
        "class External(dict):\n"
        "    pass\n"
        "\n"
        "async def charge(order):\n"
        "    return order\n"
    ),
    "tests/test_billing.py": (
        "import pytest\n"
        "from shop.billing import charge\n"
        "\n"
        "def test_charge():\n"
        "    assert charge(1) == 1\n"
    ),
}


def _graph(sources=SOURCES, visibility="public"):
    return extract_entities(sources, visibility)


def _edges(graph, kind=None):
    return {
        (edge.source, edge.target)
        for edge in graph.edges
        if kind is None or edge.kind == kind
    }


class TestNodes(unittest.TestCase):
    def test_node_ids_cover_modules_tests_classes_and_public_functions(self) -> None:
        ids = [node.id for node in _graph().nodes]
        self.assertEqual(
            ids,
            [
                "class:shop.billing.External",
                "class:shop.billing.Invoice",
                "class:shop.billing.Refund",
                "class:shop.models.Base",
                "class:shop.models.Order",
                "function:shop.billing.charge",
                "function:shop.models.Base.save",
                "function:shop.models.Order.total",
                "function:shop.models.load",
                "module:shop",
                "module:shop.billing",
                "module:shop.models",
                "test:tests.test_billing",
            ],
        )

    def test_entity_fields(self) -> None:
        nodes = {node.id: node for node in _graph().nodes}
        self.assertEqual(
            nodes["class:shop.models.Order"],
            Entity(
                "class:shop.models.Order", "class", "shop.models.Order",
                "src/shop/models.py", 13,
            ),
        )
        self.assertEqual(nodes["function:shop.models.Order.total"].line, 14)
        self.assertEqual(nodes["module:shop"].path, "src/shop/__init__.py")
        self.assertEqual(nodes["test:tests.test_billing"].kind, "test")

    def test_private_and_dunder_names_are_excluded(self) -> None:
        ids = {node.id for node in _graph().nodes}
        for hidden in (
            "class:shop.models._Cache",
            "function:shop.models._Cache.get",
            "function:shop.models._helper",
            "function:shop.models.Base._dirty",
            "function:shop.models.Base.__repr__",
        ):
            self.assertNotIn(hidden, ids)

    def test_test_file_contents_are_not_entities(self) -> None:
        ids = {node.id for node in _graph().nodes}
        self.assertNotIn("function:tests.test_billing.test_charge", ids)

    def test_nested_functions_are_ignored(self) -> None:
        graph = _graph({"pkg/a.py": "def outer():\n    def inner():\n        pass\n"})
        ids = [node.id for node in graph.nodes]
        self.assertEqual(ids, ["function:pkg.a.outer", "module:pkg.a"])


class TestEdges(unittest.TestCase):
    def test_defines_edges(self) -> None:
        self.assertEqual(
            _edges(_graph(), "defines"),
            {
                ("module:shop.billing", "class:shop.billing.External"),
                ("module:shop.billing", "class:shop.billing.Invoice"),
                ("module:shop.billing", "class:shop.billing.Refund"),
                ("module:shop.billing", "function:shop.billing.charge"),
                ("module:shop.models", "class:shop.models.Base"),
                ("module:shop.models", "class:shop.models.Order"),
                ("module:shop.models", "function:shop.models.load"),
                ("class:shop.models.Base", "function:shop.models.Base.save"),
                ("class:shop.models.Order", "function:shop.models.Order.total"),
            },
        )

    def test_imports_edges_skip_external_modules(self) -> None:
        self.assertEqual(
            _edges(_graph(), "imports"),
            {
                ("module:shop", "module:shop.models"),
                ("module:shop.billing", "module:shop.models"),
            },
        )

    def test_tests_edges(self) -> None:
        self.assertEqual(
            _edges(_graph(), "tests"),
            {("test:tests.test_billing", "module:shop.billing")},
        )

    def test_inherits_edges_resolve_local_and_imported_bases(self) -> None:
        self.assertEqual(
            _edges(_graph(), "inherits"),
            {
                ("class:shop.models.Order", "class:shop.models.Base"),
                ("class:shop.billing.Invoice", "class:shop.models.Order"),
                ("class:shop.billing.Refund", "class:shop.models.Base"),
            },
        )

    def test_edges_are_sorted_and_unique(self) -> None:
        edges = _graph().edges
        keys = [(edge.source, edge.kind, edge.target) for edge in edges]
        self.assertEqual(keys, sorted(set(keys)))

    def test_relative_imports(self) -> None:
        graph = _graph(
            {
                "pkg/__init__.py": "from . import core\n",
                "pkg/core.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from .. import core\nfrom ..core import x\n",
                "pkg/sub/other.py": "from . import leaf\nfrom .... import nowhere\n",
            }
        )
        self.assertEqual(
            _edges(graph, "imports"),
            {
                ("module:pkg", "module:pkg.core"),
                ("module:pkg.sub.leaf", "module:pkg.core"),
                ("module:pkg.sub.other", "module:pkg.sub.leaf"),
            },
        )

    def test_import_resolves_longest_module_prefix_and_ignores_self(self) -> None:
        graph = _graph(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "import pkg.a\nimport pkg.b.helper\n",
                "pkg/b.py": "def f():\n    from pkg import *\n",
            }
        )
        self.assertEqual(
            _edges(graph, "imports"),
            {("module:pkg.a", "module:pkg.b"), ("module:pkg.b", "module:pkg")},
        )

    def test_test_file_detection(self) -> None:
        graph = _graph(
            {
                "pkg/core.py": "",
                "pkg/core_test.py": "import pkg.core\n",
                "pkg/test_core.py": "",
                "pkg/conftest.py": "",
                "test/helpers.py": "",
                "pkg/testing.py": "",
            }
        )
        kinds = {node.name: node.kind for node in graph.nodes}
        self.assertEqual(
            kinds,
            {
                "pkg.core": "module",
                "pkg.core_test": "test",
                "pkg.test_core": "test",
                "pkg.conftest": "test",
                "test.helpers": "test",
                "pkg.testing": "module",
            },
        )
        self.assertEqual(
            _edges(graph, "tests"), {("test:pkg.core_test", "module:pkg.core")}
        )

    def test_test_file_and_module_may_share_a_name(self) -> None:
        graph = _graph({"tests/__init__.py": "", "src/tests.py": ""})
        self.assertEqual(
            [node.id for node in graph.nodes], ["module:tests", "test:tests"]
        )


class TestOutput(unittest.TestCase):
    def test_to_dict_shape_and_summary(self) -> None:
        data = _graph().to_dict()
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(data["visibility"], "public repo")
        self.assertEqual(
            data["summary"],
            {
                "nodes": {"module": 3, "test": 1, "class": 5, "function": 4},
                "edges": {"defines": 9, "imports": 2, "tests": 1, "inherits": 3},
            },
        )
        self.assertEqual(list(data["summary"]["nodes"]), list(NODE_KINDS))
        self.assertEqual(list(data["summary"]["edges"]), list(EDGE_KINDS))
        self.assertEqual(
            data["edges"][0], {"source": "class:shop.billing.Invoice",
                               "target": "class:shop.models.Order",
                               "kind": "inherits"},
        )

    def test_private_repo_visibility(self) -> None:
        self.assertEqual(_graph(visibility="private").visibility, "private repo")

    def test_to_json_round_trips_and_is_deterministic(self) -> None:
        first = _graph().to_json()
        reordered = dict(reversed(list(SOURCES.items())))
        self.assertEqual(first, _graph(reordered).to_json())
        self.assertEqual(json.loads(first), _graph().to_dict())

    def test_empty_sources(self) -> None:
        graph = _graph({})
        self.assertEqual(graph, EntityGraph("public repo", (), ()))
        self.assertEqual(graph.to_dict()["nodes"], [])

    def test_accepts_any_mapping_and_backslash_paths(self) -> None:
        graph = _graph(MappingProxyType({"src\\pkg\\mod.py": "def run(): pass\n"}))
        self.assertIn(
            Edge("module:pkg.mod", "function:pkg.mod.run", "defines"), graph.edges
        )
        self.assertEqual(graph.nodes[-1].path, "src/pkg/mod.py")


class TestInvalidInput(unittest.TestCase):
    def test_sources_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            extract_entities([("a.py", "")])  # type: ignore[arg-type]

    def test_path_and_source_types(self) -> None:
        with self.assertRaises(TypeError):
            extract_entities({1: ""})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            extract_entities({"a.py": b"x = 1"})  # type: ignore[dict-item]

    def test_unknown_visibility(self) -> None:
        with self.assertRaisesRegex(ValueError, "visibility"):
            extract_entities({}, "internal")

    def test_malformed_paths(self) -> None:
        for path in (
            "",
            "   ",
            "/abs/mod.py",
            "C:/repo/mod.py",
            "README.md",
            "pkg/my-mod.py",
            "../escape.py",
            "pkg//mod.py",
            "1pkg/mod.py",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                extract_entities({path: ""})

    def test_duplicate_module(self) -> None:
        with self.assertRaisesRegex(ValueError, "both name module 'pkg.mod'"):
            extract_entities({"pkg/mod.py": "", "src/pkg/mod.py": ""})

    def test_syntax_error_names_path_and_line(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'pkg/bad.py' at line 2"):
            extract_entities({"pkg/bad.py": "x = 1\ndef broken(:\n"})


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.node_engines_audit import (
    NVMRC,
    PACKAGE_JSON,
    WORKFLOWS_DIR,
    audit_node_engines,
    parse_node_range,
    ranges_overlap,
)

INF = float("inf")


class TestParseNodeRange(unittest.TestCase):
    def test_exact_and_partial_versions(self) -> None:
        self.assertEqual(parse_node_range("20.11.1"), [((20, 11, 1), (20, 11, 2))])
        self.assertEqual(parse_node_range("v20.11"), [((20, 11, 0), (20, 12, 0))])
        self.assertEqual(parse_node_range("20"), [((20, 0, 0), (21, 0, 0))])
        self.assertEqual(parse_node_range("20.x"), [((20, 0, 0), (21, 0, 0))])
        self.assertEqual(parse_node_range("=18.0.0"), [((18, 0, 0), (18, 0, 1))])

    def test_wildcards_match_everything(self) -> None:
        for text in ("*", "x", "X"):
            self.assertEqual(parse_node_range(text), [((0, 0, 0), (INF, 0, 0))])

    def test_comparators(self) -> None:
        self.assertEqual(parse_node_range(">=18"), [((18, 0, 0), (INF, 0, 0))])
        self.assertEqual(parse_node_range(">18"), [((19, 0, 0), (INF, 0, 0))])
        self.assertEqual(parse_node_range("<20"), [((0, 0, 0), (20, 0, 0))])
        self.assertEqual(parse_node_range("<=20"), [((0, 0, 0), (21, 0, 0))])
        self.assertEqual(parse_node_range(">= 18.17 < 21"), [((18, 17, 0), (21, 0, 0))])

    def test_caret_and_tilde(self) -> None:
        self.assertEqual(parse_node_range("^18.2.0"), [((18, 2, 0), (19, 0, 0))])
        self.assertEqual(parse_node_range("^0.2.3"), [((0, 2, 3), (0, 3, 0))])
        self.assertEqual(parse_node_range("^0.0.3"), [((0, 0, 3), (0, 0, 4))])
        self.assertEqual(parse_node_range("~18.2.1"), [((18, 2, 1), (18, 3, 0))])
        self.assertEqual(parse_node_range("~18"), [((18, 0, 0), (19, 0, 0))])

    def test_or_and_hyphen_ranges(self) -> None:
        self.assertEqual(
            parse_node_range("^18 || ^20"),
            [((18, 0, 0), (19, 0, 0)), ((20, 0, 0), (21, 0, 0))],
        )
        self.assertEqual(parse_node_range("18 - 20.5"), [((18, 0, 0), (20, 6, 0))])

    def test_prerelease_suffix_is_ignored(self) -> None:
        self.assertEqual(parse_node_range("21.0.0-rc.1"), [((21, 0, 0), (21, 0, 1))])

    def test_empty_intersection_is_dropped(self) -> None:
        self.assertEqual(parse_node_range(">=20 <18"), [])

    def test_unparseable(self) -> None:
        for text in ("lts/iron", "node", "abc", ">=eighteen", "18 - x.y.z.w"):
            self.assertIsNone(parse_node_range(text), text)

    def test_ranges_overlap(self) -> None:
        self.assertTrue(ranges_overlap(parse_node_range("20"), parse_node_range(">=20.9")))
        self.assertFalse(ranges_overlap(parse_node_range("18"), parse_node_range(">=20")))
        self.assertFalse(ranges_overlap(parse_node_range("20"), parse_node_range("<20")))
        self.assertTrue(ranges_overlap(parse_node_range("22"), parse_node_range("^18 || >=22")))
        self.assertFalse(ranges_overlap([], parse_node_range("*")))


class NodeEnginesAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_package(self, engines_node: object = None) -> None:
        data: dict = {"name": "demo"}
        if engines_node is not None:
            data["engines"] = {"node": engines_node}
        self.write(PACKAGE_JSON, json.dumps(data))

    def write_workflow(self, text: str, name: str = "ci.yml") -> None:
        self.write(f"{WORKFLOWS_DIR}/{name}", text)


SETUP_NODE = """\
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-node@v4
        with:
          node-version: {value}
"""


class TestAuditNodeEngines(NodeEnginesAuditTestCase):
    def test_happy_path(self) -> None:
        self.write_package(">=20 <23")
        self.write(NVMRC, "v20.11.0\n")
        self.write_workflow(
            "jobs:\n  test:\n    strategy:\n      matrix:\n        node-version: [20.x, '22.x']\n"
            "    steps:\n      - uses: actions/setup-node@v4\n        with:\n"
            "          node-version: ${{ matrix.node-version }}\n"
        )
        self.assertEqual(
            audit_node_engines(self.root),
            {
                "engines_node": ">=20 <23",
                "nvmrc": "v20.11.0",
                "ci_node_versions": [
                    {"file": ".github/workflows/ci.yml", "line": 5, "value": "20.x"},
                    {"file": ".github/workflows/ci.yml", "line": 5, "value": "22.x"},
                ],
                "ci_node_version_files": [],
                "missing": [],
                "invalid": [],
                "unresolved": [],
                "inconsistent": [],
                "ok": True,
            },
        )

    def test_accepts_string_path(self) -> None:
        self.write_package("20")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value="20"))
        self.assertTrue(audit_node_engines(str(self.root))["ok"])

    def test_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_node_engines(self.root / "missing")

    def test_non_node_repository_is_ok(self) -> None:
        self.write("README.md", "# hi\n")
        result = audit_node_engines(self.root)
        self.assertEqual(result["missing"], [])
        self.assertIsNone(result["engines_node"])
        self.assertIsNone(result["nvmrc"])
        self.assertTrue(result["ok"])

    def test_package_json_without_any_pin(self) -> None:
        self.write_package()
        result = audit_node_engines(self.root)
        self.assertEqual(result["missing"], ["ci", "engines", "nvmrc"])
        self.assertFalse(result["ok"])

    def test_nvmrc_alone_flags_other_sources(self) -> None:
        self.write(NVMRC, "18\n")
        result = audit_node_engines(self.root)
        self.assertEqual(result["missing"], ["ci", "engines"])
        self.assertEqual(result["inconsistent"], [])

    def test_nvmrc_outside_engines(self) -> None:
        self.write_package(">=20")
        self.write(NVMRC, "18.19.0\n")
        self.write_workflow(SETUP_NODE.format(value="20"))
        result = audit_node_engines(self.root)
        self.assertIn(
            {"source": ".nvmrc", "value": "18.19.0", "conflicts_with": "engines.node", "expected": ">=20"},
            result["inconsistent"],
        )
        self.assertFalse(result["ok"])

    def test_nvmrc_not_tested_in_ci(self) -> None:
        self.write_package(">=18")
        self.write(NVMRC, "22\n")
        self.write_workflow(SETUP_NODE.format(value="'18'"))
        self.assertEqual(
            audit_node_engines(self.root)["inconsistent"],
            [{"source": ".nvmrc", "value": "22", "conflicts_with": "ci", "expected": ["18"]}],
        )

    def test_ci_version_outside_engines(self) -> None:
        self.write_package("^20.9.0")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value='"16.x"  # legacy'))
        result = audit_node_engines(self.root)
        self.assertEqual(
            result["inconsistent"],
            [
                {
                    "source": ".github/workflows/ci.yml:7",
                    "value": "16.x",
                    "conflicts_with": "engines.node",
                    "expected": "^20.9.0",
                },
                {"source": ".nvmrc", "value": "20", "conflicts_with": "ci", "expected": ["16.x"]},
            ],
        )

    def test_partial_pin_overlapping_range_is_consistent(self) -> None:
        self.write_package(">=20.9")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value="20"))
        self.assertTrue(audit_node_engines(self.root)["ok"])

    def test_block_list_and_matrix_include(self) -> None:
        self.write_package("^18 || ^20")
        self.write(NVMRC, "lts/iron\n")
        self.write_workflow(
            "jobs:\n  test:\n    strategy:\n      matrix:\n        node-version:\n"
            "          # supported\n          - 18\n          - '20'\n"
            "        include:\n          - node-version: 21\n    runs-on: ubuntu-latest\n"
        )
        result = audit_node_engines(self.root)
        self.assertEqual(
            [(entry["line"], entry["value"]) for entry in result["ci_node_versions"]],
            [(7, "18"), (8, "20"), (10, "21")],
        )
        self.assertEqual(result["unresolved"], [{"source": ".nvmrc", "value": "lts/iron"}])
        self.assertEqual([entry["value"] for entry in result["inconsistent"]], ["21"])

    def test_workflows_are_read_in_sorted_order_and_yaml_suffix_only(self) -> None:
        self.write_package("20")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value="20"), name="b.yaml")
        self.write_workflow(SETUP_NODE.format(value="20.x"), name="a.yml")
        self.write_workflow(SETUP_NODE.format(value="16"), name="notes.txt")
        result = audit_node_engines(self.root)
        self.assertEqual(
            [entry["file"] for entry in result["ci_node_versions"]],
            [".github/workflows/a.yml", ".github/workflows/b.yaml"],
        )
        self.assertTrue(result["ok"])

    def test_expression_only_ci_counts_as_missing(self) -> None:
        self.write_package("20")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value="${{ matrix.node }}"))
        result = audit_node_engines(self.root)
        self.assertEqual(result["ci_node_versions"], [])
        self.assertEqual(result["missing"], ["ci"])

    def test_node_version_file(self) -> None:
        self.write_package("20")
        self.write(NVMRC, "20\n")
        self.write_workflow(
            "steps:\n  - uses: actions/setup-node@v4\n    with:\n      node-version-file: .nvmrc\n"
            "  - uses: actions/setup-node@v4\n    with:\n      node-version-file: '.node-version'\n"
        )
        result = audit_node_engines(self.root)
        self.assertEqual(
            result["ci_node_version_files"],
            [
                {"file": ".github/workflows/ci.yml", "line": 4, "value": ".nvmrc"},
                {"file": ".github/workflows/ci.yml", "line": 7, "value": ".node-version"},
            ],
        )
        self.assertEqual(result["missing"], [])
        self.assertEqual(
            result["invalid"],
            [{"source": ".github/workflows/ci.yml:7", "value": ".node-version", "reason": "file not found"}],
        )
        self.assertFalse(result["ok"])

    def test_nvmrc_comments_and_blank_file(self) -> None:
        self.write(NVMRC, "# pinned for dev\n\n  v22.1.0  # current\n")
        self.assertEqual(audit_node_engines(self.root)["nvmrc"], "v22.1.0")
        self.write(NVMRC, "\n# nothing\n")
        result = audit_node_engines(self.root)
        self.assertEqual(result["nvmrc"], "")
        self.assertEqual(result["invalid"], [{"source": ".nvmrc", "value": "", "reason": "unparseable version"}])

    def test_invalid_package_json(self) -> None:
        self.write(PACKAGE_JSON, "{not json")
        result = audit_node_engines(self.root)
        self.assertIsNone(result["engines_node"])
        self.assertEqual(result["invalid"], [{"source": "package.json", "value": None, "reason": "invalid JSON"}])
        self.assertIn("engines", result["missing"])

    def test_non_string_and_unparseable_engines(self) -> None:
        self.write_package(20)
        self.assertEqual(
            audit_node_engines(self.root)["invalid"],
            [{"source": "package.json engines.node", "value": 20, "reason": "not a string"}],
        )
        self.write_package("twenty")
        self.write(NVMRC, "18\n")
        result = audit_node_engines(self.root)
        self.assertEqual(
            result["invalid"],
            [{"source": "package.json engines.node", "value": "twenty", "reason": "unparseable version"}],
        )
        self.assertEqual(result["inconsistent"], [])

    def test_alias_in_ci_is_unresolved_not_compared(self) -> None:
        self.write_package(">=20")
        self.write(NVMRC, "20\n")
        self.write_workflow(SETUP_NODE.format(value="lts/*"))
        result = audit_node_engines(self.root)
        self.assertEqual(result["unresolved"], [{"source": ".github/workflows/ci.yml:7", "value": "lts/*"}])
        self.assertEqual(result["inconsistent"], [])
        self.assertTrue(result["ok"])

    def test_is_deterministic(self) -> None:
        self.write_package(">=18")
        self.write(NVMRC, "16\n")
        self.write_workflow(SETUP_NODE.format(value="[14, 16]"))
        self.assertEqual(audit_node_engines(self.root), audit_node_engines(self.root))


if __name__ == "__main__":
    unittest.main()

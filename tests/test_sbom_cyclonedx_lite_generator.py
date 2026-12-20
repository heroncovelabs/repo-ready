import json
import re
import unittest

from repo_ready.sbom_cyclonedx_lite_generator import (
    COMPONENT_TYPES,
    generate_cyclonedx_lite,
    generateCycloneDxLite,
)

SERIAL_PATTERN = re.compile(
    r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)

INVENTORY = [
    {"name": "requests", "version": "2.31.0", "purl": "pkg:pypi/requests@2.31.0"},
    {"name": "core", "group": "org.example", "version": "1.0", "licenses": ["MIT"]},
    {"name": "attrs", "version": "23.1.0"},
]


class TestDocumentShape(unittest.TestCase):
    def test_top_level_fields(self) -> None:
        document = generateCycloneDxLite(INVENTORY)
        self.assertEqual(document["bomFormat"], "CycloneDX")
        self.assertEqual(document["specVersion"], "1.5")
        self.assertEqual(document["version"], 1)
        self.assertRegex(document["serialNumber"], SERIAL_PATTERN)
        self.assertEqual(len(document["components"]), 3)

    def test_component_fields(self) -> None:
        document = generateCycloneDxLite(INVENTORY)
        self.assertEqual(
            document["components"],
            [
                {"type": "library", "bom-ref": "attrs@23.1.0", "name": "attrs", "version": "23.1.0"},
                {
                    "type": "library",
                    "bom-ref": "pkg:pypi/requests@2.31.0",
                    "name": "requests",
                    "version": "2.31.0",
                    "purl": "pkg:pypi/requests@2.31.0",
                },
                {
                    "type": "library",
                    "bom-ref": "org.example/core@1.0",
                    "group": "org.example",
                    "name": "core",
                    "version": "1.0",
                    "licenses": [{"license": {"id": "MIT"}}],
                },
            ],
        )

    def test_output_is_json_serializable(self) -> None:
        document = generateCycloneDxLite(INVENTORY)
        self.assertEqual(json.loads(json.dumps(document)), document)

    def test_empty_inventory(self) -> None:
        document = generateCycloneDxLite([])
        self.assertEqual(document["components"], [])
        self.assertRegex(document["serialNumber"], SERIAL_PATTERN)
        self.assertEqual(document, generateCycloneDxLite(iter(())))

    def test_snake_case_alias(self) -> None:
        self.assertIs(generate_cyclonedx_lite, generateCycloneDxLite)


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_matter(self) -> None:
        forward = generateCycloneDxLite(INVENTORY)
        backward = generateCycloneDxLite(list(reversed(INVENTORY)))
        self.assertEqual(forward, backward)

    def test_serial_is_stable_across_calls(self) -> None:
        first = generateCycloneDxLite(INVENTORY)["serialNumber"]
        second = generateCycloneDxLite([dict(entry) for entry in INVENTORY])["serialNumber"]
        self.assertEqual(first, second)

    def test_serial_changes_with_content(self) -> None:
        base = generateCycloneDxLite([{"name": "attrs", "version": "23.1.0"}])
        bumped = generateCycloneDxLite([{"name": "attrs", "version": "23.2.0"}])
        self.assertNotEqual(base["serialNumber"], bumped["serialNumber"])

    def test_sort_by_group_then_name_then_version(self) -> None:
        document = generateCycloneDxLite(
            [
                {"name": "b", "version": "2"},
                {"name": "a", "group": "z"},
                {"name": "b", "version": "10"},
                {"name": "a"},
            ]
        )
        self.assertEqual(
            [component["bom-ref"] for component in document["components"]],
            ["a", "b@10", "b@2", "z/a"],
        )


class TestNormalization(unittest.TestCase):
    def test_optional_fields_omitted_when_absent_or_blank(self) -> None:
        document = generateCycloneDxLite(
            [{"name": " lib ", "version": "  ", "group": None, "purl": "", "licenses": []}]
        )
        self.assertEqual(
            document["components"], [{"type": "library", "bom-ref": "lib", "name": "lib"}]
        )

    def test_explicit_type(self) -> None:
        document = generateCycloneDxLite([{"name": "app", "type": "application"}])
        self.assertEqual(document["components"][0]["type"], "application")
        self.assertIn("framework", COMPONENT_TYPES)

    def test_licenses_sorted_deduplicated_and_classified(self) -> None:
        document = generateCycloneDxLite(
            [{"name": "x", "licenses": ["MIT", "Apache-2.0", " MIT ", "Custom License", ""]}]
        )
        self.assertEqual(
            document["components"][0]["licenses"],
            [
                {"license": {"id": "Apache-2.0"}},
                {"license": {"name": "Custom License"}},
                {"license": {"id": "MIT"}},
            ],
        )

    def test_extra_keys_ignored(self) -> None:
        document = generateCycloneDxLite([{"name": "x", "scope": "dev"}])
        self.assertEqual(document["components"], [{"type": "library", "bom-ref": "x", "name": "x"}])

    def test_exact_duplicates_collapse(self) -> None:
        document = generateCycloneDxLite(
            [{"name": "x", "version": "1"}, {"name": "x", "version": "1 "}]
        )
        self.assertEqual(len(document["components"]), 1)
        self.assertEqual(document, generateCycloneDxLite([{"name": "x", "version": "1"}]))

    def test_accepts_generator(self) -> None:
        document = generateCycloneDxLite(entry for entry in INVENTORY)
        self.assertEqual(document, generateCycloneDxLite(INVENTORY))


class TestErrors(unittest.TestCase):
    def test_components_must_be_iterable_of_mappings(self) -> None:
        for bad in ("abc", b"abc", {"name": "x"}, 42, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                generateCycloneDxLite(bad)  # type: ignore[arg-type]

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            generateCycloneDxLite(["requests"])  # type: ignore[list-item]

    def test_name_required(self) -> None:
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"version": "1"}])
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"name": 3}])
        with self.assertRaises(ValueError):
            generateCycloneDxLite([{"name": "   "}])

    def test_field_types(self) -> None:
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"name": "x", "version": 1.0}])
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"name": "x", "licenses": "MIT"}])
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"name": "x", "licenses": [1]}])
        with self.assertRaises(TypeError):
            generateCycloneDxLite([{"name": "x", "licenses": 5}])

    def test_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            generateCycloneDxLite([{"name": "x", "type": "gadget"}])

    def test_conflicting_bom_ref(self) -> None:
        with self.assertRaises(ValueError):
            generateCycloneDxLite(
                [
                    {"name": "x", "version": "1", "licenses": ["MIT"]},
                    {"name": "x", "version": "1", "licenses": ["BSD-3-Clause"]},
                ]
            )


if __name__ == "__main__":
    unittest.main()

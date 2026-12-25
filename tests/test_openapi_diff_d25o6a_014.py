import copy
import unittest

from repo_ready.openapi_diff_d25o6a_014 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi_specs,
)


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "required": False},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "string"},
                                            "name": {"type": "string"},
                                        },
                                    }
                                }
                            }
                        },
                        "404": {"description": "not found"},
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "kind": {
                                            "type": "string",
                                            "enum": ["dog", "cat", "bird"],
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {
                "delete": {
                    "parameters": [
                        {"name": "id", "in": "path", "required": True},
                    ],
                    "responses": {"204": {"description": "gone"}},
                },
            },
        },
    }


def changes_of(result) -> list[tuple[str, str, str, str]]:
    return [(c.severity, c.kind, c.path, c.location) for c in result.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        result = compare_openapi_specs(base_spec(), base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_specs_have_no_changes(self) -> None:
        result = compare_openapi_specs({}, {"paths": {}})
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/pets/{id}"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "path_removed", "/pets/{id}", "paths")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/pets"]["post"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "operation_removed", "/pets", "operation")],
        )
        self.assertEqual(result.changes[0].method, "post")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/pets"]["get"]["responses"]["404"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "response_status_removed", "/pets", "responses.404")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = base_spec()
        props = candidate["paths"]["/pets"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]
        del props["name"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "response_property_removed",
                    "/pets",
                    "responses.200.name",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "parameter_became_required",
                    "/pets",
                    "parameters.query.limit",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "token", "in": "header", "required": True}
        )
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "parameter_required_added",
                    "/pets",
                    "parameters.header.token",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    NON_BREAKING,
                    "parameter_added",
                    "/pets",
                    "parameters.query.offset",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "parameter_removed",
                    "/pets",
                    "parameters.query.limit",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_malformed_parameter_raises(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = [{"in": "query"}]
        with self.assertRaises(ValueError):
            compare_openapi_specs(base_spec(), candidate)


class TestRequestBodyFields(unittest.TestCase):
    def _post_schema(self, spec: dict) -> dict:
        return spec["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = base_spec()
        self._post_schema(candidate)["properties"]["age"] = {"type": "integer"}
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    NON_BREAKING,
                    "request_field_optional_added",
                    "/pets",
                    "requestBody.age",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_field_is_breaking(self) -> None:
        candidate = base_spec()
        self._post_schema(candidate)["properties"]["age"] = {"type": "integer"}
        self._post_schema(candidate)["required"] = ["name", "age"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "request_field_required_added",
                    "/pets",
                    "requestBody.age",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        self._post_schema(candidate)["required"] = ["name", "kind"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "request_field_became_required",
                    "/pets",
                    "requestBody.kind",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        candidate = base_spec()
        del self._post_schema(candidate)["properties"]["kind"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    NON_BREAKING,
                    "request_field_removed",
                    "/pets",
                    "requestBody.kind",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_enum_narrowing_is_breaking(self) -> None:
        candidate = base_spec()
        self._post_schema(candidate)["properties"]["kind"]["enum"] = ["dog", "cat"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "enum_narrowed", "/pets", "requestBody.kind")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_enum_widening_is_non_breaking(self) -> None:
        candidate = base_spec()
        self._post_schema(candidate)["properties"]["kind"]["enum"] = [
            "dog",
            "cat",
            "bird",
            "fish",
        ]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_request_body_removed_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/pets"]["post"]["requestBody"]
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "request_body_removed", "/pets", "requestBody")],
        )
        self.assertTrue(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def _nested_spec(self, owner_props: dict, owner_required: list) -> dict:
        spec = base_spec()
        spec["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["owner"] = {
            "type": "object",
            "required": owner_required,
            "properties": owner_props,
        }
        return spec

    def test_nested_additive_optional_field_is_non_breaking(self) -> None:
        old = self._nested_spec({"email": {"type": "string"}}, [])
        new = self._nested_spec(
            {"email": {"type": "string"}, "phone": {"type": "string"}}, []
        )
        result = compare_openapi_specs(old, new)
        self.assertEqual(
            changes_of(result),
            [
                (
                    NON_BREAKING,
                    "request_field_optional_added",
                    "/pets",
                    "requestBody.owner.phone",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_nested_newly_required_field_is_breaking(self) -> None:
        old = self._nested_spec({"email": {"type": "string"}}, [])
        new = self._nested_spec(
            {"email": {"type": "string"}, "phone": {"type": "string"}},
            ["phone"],
        )
        result = compare_openapi_specs(old, new)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "request_field_required_added",
                    "/pets",
                    "requestBody.owner.phone",
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_enum_narrowing_is_breaking(self) -> None:
        old = self._nested_spec(
            {"tier": {"type": "string", "enum": ["a", "b"]}}, []
        )
        new = self._nested_spec(
            {"tier": {"type": "string", "enum": ["a"]}}, []
        )
        result = compare_openapi_specs(old, new)
        self.assertEqual(
            changes_of(result),
            [(BREAKING, "enum_narrowed", "/pets", "requestBody.owner.tier")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_array_items_are_compared(self) -> None:
        def spec_with_items(item_props: dict) -> dict:
            spec = base_spec()
            spec["paths"]["/pets"]["get"]["responses"]["200"]["content"][
                "application/json"
            ]["schema"]["properties"]["tags"] = {
                "type": "array",
                "items": {"type": "object", "properties": item_props},
            }
            return spec

        old = spec_with_items({"label": {"type": "string"}})
        new = spec_with_items({})
        result = compare_openapi_specs(old, new)
        self.assertEqual(
            changes_of(result),
            [
                (
                    BREAKING,
                    "response_property_removed",
                    "/pets",
                    "responses.200.tags[].label",
                )
            ],
        )


class TestResponseChanges(unittest.TestCase):
    def test_added_response_status_is_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["responses"]["500"] = {
            "description": "boom"
        }
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [(NON_BREAKING, "response_status_added", "/pets", "responses.500")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        candidate = base_spec()
        props = candidate["paths"]["/pets"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]
        props["color"] = {"type": "string"}
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (
                    NON_BREAKING,
                    "response_property_added",
                    "/pets",
                    "responses.200.color",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestAddedPathsAndOperations(unittest.TestCase):
    def test_added_path_and_operation_are_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/pets"]["put"] = {"responses": {"200": {}}}
        result = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(
            changes_of(result),
            [
                (NON_BREAKING, "path_added", "/owners", "paths"),
                (NON_BREAKING, "operation_added", "/pets", "operation"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminismAndInputs(unittest.TestCase):
    def test_output_is_sorted_and_stable(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["get"]
        candidate["paths"]["/aaa"] = {"get": {"responses": {"200": {}}}}
        first = compare_openapi_specs(base_spec(), candidate)
        second = compare_openapi_specs(base_spec(), candidate)
        self.assertEqual(first, second)
        self.assertEqual(
            [c.path for c in first.changes],
            ["/aaa", "/pets", "/pets/{id}"],
        )

    def test_inputs_are_not_mutated(self) -> None:
        old = base_spec()
        new = base_spec()
        new["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        compare_openapi_specs(old, new)
        self.assertEqual(old, old_copy)
        self.assertEqual(new, new_copy)

    def test_non_mapping_spec_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi_specs([], {})
        with self.assertRaises(TypeError):
            compare_openapi_specs({}, None)

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs({"paths": []}, {})

    def test_malformed_path_item_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs({"paths": {"/x": "oops"}}, {"paths": {}})


class TestMoreErrorPaths(unittest.TestCase):
    def test_parameters_not_a_list_raises_value_error(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = "limit"
        with self.assertRaises(ValueError):
            compare_openapi_specs(base_spec(), candidate)

    def test_schema_nesting_beyond_maximum_depth_raises(self) -> None:
        # Build a chain of 70 nested object schemas, deeper than the 64 limit.
        chain: dict = {"type": "object", "properties": {}}
        for _ in range(70):
            chain = {"type": "object", "properties": {"n": chain}}
        old = base_spec()
        new = base_spec()
        for spec in (old, new):
            spec["paths"]["/pets"]["post"]["requestBody"]["content"][
                "application/json"
            ]["schema"]["properties"]["chain"] = chain
        with self.assertRaises(ValueError):
            compare_openapi_specs(old, new)


if __name__ == "__main__":
    unittest.main()

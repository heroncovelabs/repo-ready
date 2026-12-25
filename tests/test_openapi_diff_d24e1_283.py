import copy
import unittest

from repo_ready.openapi_diff_d24e1_283 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compareOpenApiSpecs,
)


def _doc(**overrides):
    base = {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                        },
                                    }
                                }
                            },
                        }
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
                                        "kind": {"type": "string", "enum": ["cat", "dog"]},
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
    }
    base.update(overrides)
    return base


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compareOpenApiSpecs(_doc(), _doc())
        self.assertEqual(report.changes, [])
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, [])

    def test_empty_documents(self) -> None:
        report = compareOpenApiSpecs({}, {"paths": {}})
        self.assertEqual(report.changes, [])
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/pets/{id}"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "endpoint_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/pets/{id}")
        self.assertIsNone(change.method)

    def test_removed_method_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/pets"]["post"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "endpoint_removed")
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_response_status_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/pets/{id}"]["delete"]["responses"]["204"]
        cand["paths"]["/pets/{id}"]["delete"]["responses"]["404"] = {"description": "nf"}
        report = compareOpenApiSpecs(_doc(), cand)
        kinds = _kinds(report)
        self.assertIn(("response_status_removed", True), kinds)
        self.assertIn(("response_status_added", False), kinds)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        cand = _doc()
        props = cand["paths"]["/pets"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]
        del props["name"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "name")
        self.assertEqual(change.location, "response 200")


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "owner", "in": "query", "required": True})
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_required_added", True)])
        self.assertEqual(report.changes[0].name, "owner")
        self.assertEqual(report.changes[0].location, "query")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_became_required_is_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_required_added", True)])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"})
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/pets"]["get"]["parameters"] = []
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameters_are_always_required(self) -> None:
        cand = _doc()
        # A path-level parameter without "required" is still required.
        cand["paths"]["/pets/{id}"]["parameters"] = [{"name": "id", "in": "path"}]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(report.changes, [])

    def test_operation_parameter_overrides_path_level(self) -> None:
        base = _doc()
        base["paths"]["/pets/{id}"]["parameters"].append({"name": "x", "in": "query"})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets/{id}"]["delete"]["parameters"] = [
            {"name": "x", "in": "query", "required": True}]
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_required_added", True)])

    def test_parameter_ref_is_resolved(self) -> None:
        base = _doc()
        base["components"] = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base["paths"]["/pets"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Limit"}]
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_required_added", True)])


class TestRequestFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["tag"] = {"type": "string"}
        schema["required"].append("tag")
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("request_field_required_added", True)])
        self.assertEqual(report.changes[0].name, "tag")
        self.assertEqual(report.changes[0].location, "request")

    def test_existing_field_became_required_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"].append("kind")
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("request_field_required_added", True)])

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["kind"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_required_field_removed_from_required_list_is_not_reported(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"] = []
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(report.changes, [])


class TestEnums(unittest.TestCase):
    def _kind_schema(self, doc):
        return doc["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["kind"]

    def test_narrowed_enum_is_breaking(self) -> None:
        cand = _doc()
        self._kind_schema(cand)["enum"] = ["cat"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("'dog'", report.changes[0].detail)

    def test_widened_enum_is_non_breaking(self) -> None:
        cand = _doc()
        self._kind_schema(cand)["enum"] = ["cat", "dog", "fish"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_enum_introduced_is_narrowed(self) -> None:
        base = _doc()
        del self._kind_schema(base)["enum"]
        report = compareOpenApiSpecs(base, _doc())
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_enum_dropped_is_widened(self) -> None:
        cand = _doc()
        del self._kind_schema(cand)["enum"]
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_diffs(self) -> None:
        base = _doc()
        base["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["owner"] = {
            "type": "object",
            "properties": {"zip": {"type": "string"}},
        }
        cand = copy.deepcopy(base)
        owner = cand["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["owner"]
        owner["required"] = ["zip"]
        owner["properties"]["street"] = {"type": "string"}
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(
            _kinds(report), [("request_field_required_added", True), ("request_field_added", False)])
        self.assertEqual([c.name for c in report.changes], ["owner.zip", "owner.street"])

    def test_nested_array_items_and_ref(self) -> None:
        base = _doc()
        base["components"] = {"schemas": {"Tag": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
        }}}
        base["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"] = {"type": "array", "items": {"$ref": "#/components/schemas/Tag"}}
        cand = copy.deepcopy(base)
        del cand["components"]["schemas"]["Tag"]["properties"]["label"]
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertEqual(report.changes[0].name, "[].label")

    def test_nested_enum_narrowed(self) -> None:
        base = _doc()
        base["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"]["meta"] = {"type": "object", "properties": {
                "color": {"type": "string", "enum": ["red", "blue"]}}}
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["meta"]["properties"]["color"]["enum"] = ["red"]
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertEqual(report.changes[0].name, "meta.color")

    def test_self_referencing_schema_terminates(self) -> None:
        base = {"paths": {"/n": {"post": {
            "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}},
            "responses": {"200": {"description": "ok"}}}}},
            "components": {"schemas": {"Node": {"type": "object", "properties": {
                "next": {"$ref": "#/components/schemas/Node"}, "v": {"type": "integer"}}}}}}
        cand = copy.deepcopy(base)
        del cand["components"]["schemas"]["Node"]["properties"]["v"]
        report = compareOpenApiSpecs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])
        self.assertEqual(report.changes[0].name, "v")


class TestEndpointAdditions(unittest.TestCase):
    def test_added_path_and_method_are_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        cand["paths"]["/pets/{id}"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(
            sorted((c.kind, c.path, c.method) for c in report.changes),
            [("endpoint_added", "/owners", None), ("endpoint_added", "/pets/{id}", "put")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestReportAndDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        cand = _doc()
        del cand["paths"]["/pets/{id}"]
        del cand["paths"]["/pets"]["post"]
        cand["paths"]["/pets"]["get"]["parameters"].append({"name": "z", "in": "query", "required": True})
        first = compareOpenApiSpecs(_doc(), cand)
        second = compareOpenApiSpecs(_doc(), cand)
        self.assertEqual(first.changes, second.changes)
        keys = [(c.path, c.method or "") for c in first.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1])))
        self.assertIsInstance(first, OpenApiDiffReport)
        self.assertIsInstance(first.changes[0], OpenApiChange)

    def test_breaking_kinds_are_subset_of_change_kinds(self) -> None:
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))

    def test_inputs_are_not_mutated(self) -> None:
        base, cand = _doc(), _doc()
        del cand["paths"]["/pets"]
        before = copy.deepcopy((base, cand))
        compareOpenApiSpecs(base, cand)
        self.assertEqual((base, cand), before)

    def test_non_mapping_documents_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compareOpenApiSpecs(None, _doc())
        with self.assertRaises(TypeError):
            compareOpenApiSpecs(_doc(), ["not", "a", "mapping"])

    def test_non_mapping_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compareOpenApiSpecs({"paths": []}, _doc())
        with self.assertRaises(ValueError):
            compareOpenApiSpecs(_doc(), {"paths": "x"})

    def test_missing_paths_is_treated_as_empty(self) -> None:
        report = compareOpenApiSpecs({}, _doc())
        self.assertEqual([c.kind for c in report.changes], ["endpoint_added", "endpoint_added"])


if __name__ == "__main__":
    unittest.main()

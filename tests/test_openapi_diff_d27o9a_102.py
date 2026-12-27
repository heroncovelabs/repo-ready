import copy
import unittest

from repo_ready.openapi_diff_d27o9a_102 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    ComparisonReport,
    compare_openapi,
)


def _schema_response(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _body_spec(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/items": {
                "post": {
                    "requestBody": body,
                    "responses": _schema_response({"type": "object"}),
                }
            }
        },
    }


def _param_spec(param):
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/items": {
                "get": {
                    "parameters": [param],
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }


def _resp_spec(schema):
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/items": {
                "get": {"responses": _schema_response(schema)},
            }
        },
    }


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": {"description": "ok"}, "404": {"description": "missing"}},
            },
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
}


def _diff(base, cand):
    return compare_openapi(base, cand)


def _only(report, kind):
    return [c for c in report.changes if c.kind == kind]


def _one(report, kind):
    found = _only(report, kind)
    if len(found) != 1:
        raise AssertionError(f"expected one {kind!r} record, got {len(found)}: {report.changes}")
    return found[0]


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        report = _diff(BASE, cand)
        change = _one(report, "path_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.path, "/health")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = _diff(BASE, cand)
        self.assertEqual(_one(report, "path_added").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["post"]
        change = _one(_diff(BASE, cand), "operation_removed")
        self.assertEqual((change.severity, change.path, change.method), (BREAKING, "/users", "post"))

    def test_added_method_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        change = _one(_diff(BASE, cand), "operation_added")
        self.assertEqual((change.severity, change.method), (NON_BREAKING, "delete"))

    def test_identical_documents_have_no_changes(self):
        report = _diff(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "token", "in": "header", "required": True})
        report = _diff(BASE, cand)
        change = _one(report, "parameter_added_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "parameters[header:token]")

    def test_new_optional_parameter_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = _diff(BASE, cand)
        self.assertEqual(_one(report, "parameter_added").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(_one(_diff(BASE, cand), "parameter_became_required").severity, BREAKING)

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = _param_spec({"name": "id", "in": "query", "required": True})
        cand = _param_spec({"name": "id", "in": "query", "required": False})
        report = _diff(base, cand)
        self.assertEqual(_one(report, "parameter_became_optional").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"] = []
        self.assertEqual(_one(_diff(BASE, cand), "parameter_removed").severity, NON_BREAKING)

    def test_path_level_parameters_are_merged_into_operations(self):
        base = {"paths": {"/a/{id}": {"parameters": [{"name": "id", "in": "path"}],
                                      "get": {"responses": {"200": {"description": "ok"}}}}}}
        cand = copy.deepcopy(base)
        cand["paths"]["/a/{id}"]["parameters"] = []
        # path parameters are always required; removing the path-level declaration removes it
        report = _diff(base, cand)
        self.assertEqual(_one(report, "parameter_removed").location, "parameters[path:id]")

    def test_enum_added_to_parameter_is_breaking(self):
        base = _param_spec({"name": "sort", "in": "query", "schema": {"type": "string"}})
        cand = _param_spec({"name": "sort", "in": "query",
                            "schema": {"type": "string", "enum": ["asc", "desc"]}})
        change = _one(_diff(base, cand), "enum_added")
        self.assertEqual((change.severity, change.location), (BREAKING, "parameters[query:sort].schema"))


class TestRequestBody(unittest.TestCase):
    def test_request_body_added_as_required_is_breaking(self):
        base = {"paths": {"/items": {"post": {"responses": {"200": {"description": "ok"}}}}}}
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"] = {"required": True, "content": {}}
        self.assertEqual(_one(_diff(base, cand), "request_body_added_required").severity, BREAKING)

    def test_request_body_added_as_optional_is_non_breaking(self):
        base = {"paths": {"/items": {"post": {"responses": {"200": {"description": "ok"}}}}}}
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"] = {"content": {}}
        self.assertEqual(_one(_diff(base, cand), "request_body_added").severity, NON_BREAKING)

    def test_request_body_becoming_required_is_breaking(self):
        base = _body_spec({"type": "object"})
        cand = _body_spec({"type": "object"}, required=True)
        report = _diff(base, cand)
        self.assertEqual(_one(report, "request_body_became_required").severity, BREAKING)
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_becoming_optional_is_non_breaking(self):
        base = _body_spec({"type": "object"}, required=True)
        cand = _body_spec({"type": "object"}, required=False)
        report = _diff(base, cand)
        self.assertEqual(_one(report, "request_body_became_optional").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_removed_is_non_breaking(self):
        base = _body_spec({"type": "object"})
        cand = copy.deepcopy(base)
        del cand["paths"]["/items"]["post"]["requestBody"]
        self.assertEqual(_one(_diff(base, cand), "request_body_removed").severity, NON_BREAKING)

    def test_removed_media_type_is_breaking(self):
        base = _body_spec({"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        report = _diff(base, cand)
        self.assertEqual(_one(report, "media_type_removed").severity, BREAKING)
        self.assertEqual(_one(report, "media_type_added").severity, NON_BREAKING)


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["get"]["responses"]["404"]
        change = _one(_diff(BASE, cand), "status_code_removed")
        self.assertEqual((change.severity, change.location), (BREAKING, "responses[404]"))

    def test_added_status_code_is_non_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["responses"]["500"] = {"description": "boom"}
        self.assertEqual(_one(_diff(BASE, cand), "status_code_added").severity, NON_BREAKING)

    def test_removed_response_property_is_breaking(self):
        base = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _one(_diff(base, cand), "property_removed")
        self.assertEqual((change.severity, change.location),
                         (BREAKING, "responses[200].content[application/json].schema.properties.name"))

    def test_added_response_property_is_non_breaking(self):
        base = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}})
        report = _diff(base, cand)
        self.assertEqual(_one(report, "property_added").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_response_property_becoming_optional_is_breaking(self):
        base = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertEqual(_one(_diff(base, cand), "property_became_optional").severity, BREAKING)

    def test_response_property_becoming_required_is_non_breaking(self):
        base = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_spec({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertEqual(_one(_diff(base, cand), "property_became_required").severity, NON_BREAKING)

    def test_response_type_change_is_breaking(self):
        base = _resp_spec({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = _resp_spec({"type": "object", "properties": {"n": {"type": "string"}}})
        change = _one(_diff(base, cand), "type_changed")
        self.assertEqual(change.severity, BREAKING)
        self.assertTrue(change.location.endswith("properties.n"))

    def test_response_enum_narrowed_is_breaking(self):
        base = _resp_spec({"type": "string", "enum": ["a", "b", "c"]})
        cand = _resp_spec({"type": "string", "enum": ["a", "b"]})
        change = _one(_diff(base, cand), "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)
        self.assertIn('"c"', change.detail)

    def test_response_enum_added_to_schema_without_one_is_breaking(self):
        base = _resp_spec({"type": "string"})
        cand = _resp_spec({"type": "string", "enum": ["a"]})
        self.assertEqual(_one(_diff(base, cand), "enum_added").severity, BREAKING)

    def test_response_enum_gained_value_is_non_breaking(self):
        base = _resp_spec({"type": "string", "enum": ["a"]})
        cand = _resp_spec({"type": "string", "enum": ["a", "b"]})
        self.assertEqual(_one(_diff(base, cand), "enum_widened").severity, NON_BREAKING)

    def test_response_enum_removed_is_non_breaking(self):
        base = _resp_spec({"type": "string", "enum": ["a"]})
        cand = _resp_spec({"type": "string"})
        self.assertEqual(_one(_diff(base, cand), "enum_removed").severity, NON_BREAKING)


class TestRequestSchemaFields(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_spec({"type": "object", "properties": {"name": {"type": "string"},
                                                             "email": {"type": "string"}},
                           "required": ["email"]})
        report = _diff(base, cand)
        change = _one(report, "property_added_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertTrue(change.location.endswith("properties.email"))
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_spec({"type": "object", "properties": {"name": {"type": "string"},
                                                             "nickname": {"type": "string"}}})
        report = _diff(base, cand)
        self.assertEqual(_one(report, "property_added").severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_becoming_required_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_spec({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        self.assertEqual(_one(_diff(base, cand), "property_became_required").severity, BREAKING)

    def test_request_field_becoming_optional_is_non_breaking(self):
        base = _body_spec({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        cand = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(_one(_diff(base, cand), "property_became_optional").severity, NON_BREAKING)

    def test_removed_request_field_is_non_breaking(self):
        base = _body_spec({"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "string"}}})
        cand = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(_one(_diff(base, cand), "property_removed").severity, NON_BREAKING)

    def test_request_field_type_change_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = _body_spec({"type": "object", "properties": {"age": {"type": "string"}}})
        self.assertEqual(_one(_diff(base, cand), "type_changed").severity, BREAKING)

    def test_request_enum_narrowed_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertEqual(_one(_diff(base, cand), "enum_narrowed").severity, BREAKING)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        self.assertEqual(_one(_diff(base, cand), "enum_widened").severity, NON_BREAKING)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _body_spec({"type": "object", "properties": {"color": {"type": "string"}}})
        self.assertEqual(_one(_diff(base, cand), "enum_removed").severity, NON_BREAKING)

    def test_request_enum_added_to_field_without_one_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string"}}})
        cand = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertEqual(_one(_diff(base, cand), "enum_added").severity, BREAKING)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_field_change_reports_full_location(self):
        base = _body_spec({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = _body_spec({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}},
                        "required": ["zip"]}}})
        change = _one(_diff(base, cand), "property_became_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "requestBody.content[application/json].schema.properties.address.properties.zip")

    def test_nested_enum_narrowing_inside_array_items_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}})
        cand = _body_spec({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a"]}}}})
        change = _one(_diff(base, cand), "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)
        self.assertTrue(change.location.endswith("properties.tags.items"))

    def test_refs_are_resolved_for_nested_schemas(self):
        def spec(enum):
            doc = _body_spec({"$ref": "#/components/schemas/Item"})
            doc["components"] = {"schemas": {"Item": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": enum}}}}}
            return doc
        report = _diff(spec(["a", "b"]), spec(["a"]))
        self.assertEqual(_one(report, "enum_narrowed").severity, BREAKING)

    def test_recursive_schema_terminates(self):
        def spec(extra):
            node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
            if extra:
                node["properties"]["label"] = {"type": "string"}
            doc = _body_spec({"$ref": "#/components/schemas/Node"})
            doc["components"] = {"schemas": {"Node": node}}
            return doc
        report = _diff(spec(False), spec(True))
        self.assertEqual(_one(report, "property_added").severity, NON_BREAKING)


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        del cand["paths"]["/users"]["post"]
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        forward = _diff(BASE, cand)
        reversed_base = dict(reversed(list(BASE.items())))
        reversed_cand = dict(reversed(list(cand.items())))
        backward = _diff(reversed_base, reversed_cand)
        self.assertEqual(forward.changes, backward.changes)
        self.assertEqual(list(forward.changes), sorted(
            forward.changes, key=lambda c: (c.path, c.method, c.location, c.kind, c.detail)))
        self.assertIsInstance(forward, ComparisonReport)
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in forward.changes))

    def test_to_dict_exposes_verdict_and_records(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        data = _diff(BASE, cand).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], {})

    def test_unresolvable_ref_is_rejected(self):
        base = _body_spec({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            _diff(base, copy.deepcopy(base))


if __name__ == "__main__":
    unittest.main()

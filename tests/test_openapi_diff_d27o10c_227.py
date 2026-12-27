import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_227 import (
    BREAKING_KINDS,
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def spec(paths=None, schemas=None, parameters=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    components = {}
    if schemas is not None:
        components["schemas"] = schemas
    if parameters is not None:
        components["parameters"] = parameters
    if components:
        doc["components"] = components
    return doc


def op_with_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return {
        "requestBody": body,
        "responses": {"200": {"description": "ok"}},
    }


def resp_op(schema):
    return {
        "responses": {
            "200": {"description": "ok", "content": {"application/json": {"schema": schema}}}
        }
    }


def kinds(report, breaking=None):
    return [
        c.kind
        for c in report.changes
        if breaking is None or c.breaking is breaking
    ]


def only(report):
    """Return the single change record, asserting there is exactly one."""
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


class TestRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi_specs(base, spec({}))
        change = only(report)
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = spec({"/a": {
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        }})
        cand = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.method, change.path), ("operation_removed", "delete", "/a"))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "string"})}})
        base["paths"]["/a"]["get"]["responses"]["404"] = {"description": "nf"}
        cand = spec({"/a": {"get": resp_op({"type": "string"})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["status_code_removed"])
        self.assertTrue(report.has_breaking_changes)


class TestAdditions(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        report = compare_openapi_specs(spec({}), spec({"/new": {"get": {"responses": {}}}}))
        change = only(report)
        self.assertEqual((change.kind, change.path, change.breaking), ("path_added", "/new", False))
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {}}}})
        cand = spec({"/a": {"get": {"responses": {}}, "post": {"responses": {}}}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.method, change.breaking), ("operation_added", "post", False))
        self.assertFalse(report.has_breaking_changes)

    def test_added_status_code_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"get": {"responses": {
            "200": {"description": "ok"}, "202": {"description": "queued"}}}}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.target, change.breaking), ("status_code_added", "response:202", False))
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "object", "properties": {"id": {"type": "string"}}})}})
        cand = spec({"/a": {"get": resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.target, change.breaking), ("property_added", "response:200[application/json].name", False))
        self.assertFalse(report.has_breaking_changes)

    def test_added_media_type_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}}}}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["media_type_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_field_is_non_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object", "properties": {"a": {"type": "string"}}})}})
        cand = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "a": {"type": "string"}, "note": {"type": "string"}}})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["field_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_parameter_is_non_breaking(self):
        base = spec({"/a": {"get": {"parameters": [], "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["parameter_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_body_is_non_breaking(self):
        base = spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"post": op_with_body({"type": "object"}, required=False)}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["request_body_added"])
        self.assertFalse(report.has_breaking_changes)


class TestRequiredness(unittest.TestCase):
    def test_newly_required_query_param_is_breaking(self):
        base = spec({"/a": {"get": {"parameters": [], "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}],
            "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.breaking), ("parameter_added_required", True))
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_became_required_is_breaking(self):
        base = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}],
            "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["parameter_became_required"])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_became_optional_is_non_breaking(self):
        base = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}],
            "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["parameter_became_optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_became_required_is_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        cand = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "a": {"type": "string"}}, "required": ["a"]})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["field_became_required"])
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object", "properties": {}})}})
        cand = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "email": {"type": "string"}}, "required": ["email"]})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["required_field_added"])
        self.assertTrue(report.has_breaking_changes)

    def test_request_field_became_optional_is_non_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "a": {"type": "string"}}, "required": ["a"]})}})
        cand = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["field_became_optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_became_required_is_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object"}, required=False)}})
        cand = spec({"/a": {"post": op_with_body({"type": "object"}, required=True)}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["request_body_became_required"])
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_became_optional_is_non_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object"}, required=True)}})
        cand = spec({"/a": {"post": op_with_body({"type": "object"}, required=False)}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["request_body_became_optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_body_is_breaking(self):
        base = spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"post": op_with_body({"type": "object"}, required=True)}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["request_body_added_required"])
        self.assertTrue(report.has_breaking_changes)


class TestTypesAndEnums(unittest.TestCase):
    def test_changed_type_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "integer"})}})
        cand = spec({"/a": {"get": resp_op({"type": "string"})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["type_changed"])
        self.assertTrue(report.has_breaking_changes)

    def test_changed_parameter_type_is_breaking(self):
        base = spec({"/a": {"get": {"parameters": [
            {"name": "n", "in": "query", "schema": {"type": "integer"}}], "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "n", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["type_changed"])
        self.assertTrue(report.has_breaking_changes)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "string", "enum": ["a", "b"]})}})
        cand = spec({"/a": {"post": op_with_body({"type": "string", "enum": ["a", "b", "c"]})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "string", "enum": ["a", "b"]})}})
        cand = spec({"/a": {"post": op_with_body({"type": "string"})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_removed"])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_added_to_parameter_without_one_is_breaking(self):
        base = spec({"/a": {"get": {"parameters": [
            {"name": "s", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x"]}}],
            "responses": {}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_added"])
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "string", "enum": ["a", "b"]})}})
        cand = spec({"/a": {"post": op_with_body({"type": "string", "enum": ["a"]})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_narrowed"])
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_response_enum_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "string", "enum": ["a", "b"]})}})
        cand = spec({"/a": {"get": resp_op({"type": "string", "enum": ["a"]})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_narrowed"])
        self.assertTrue(report.has_breaking_changes)

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "string", "enum": ["a"]})}})
        cand = spec({"/a": {"get": resp_op({"type": "string"})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_removed"])
        self.assertFalse(report.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})}})
        cand = spec({"/a": {"get": resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}})}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.breaking), ("property_removed", True))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_media_type_is_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}}}}}}}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["text/plain"]
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["media_type_removed"])
        self.assertTrue(report.has_breaking_changes)


class TestNestedAndRefs(unittest.TestCase):
    def test_nested_request_field_required_is_breaking(self):
        base = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})}})
        cand = spec({"/a": {"post": op_with_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}},
                        "required": ["zip"]}}})}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.target), ("field_became_required", "request_body[application/json].address.zip"))
        self.assertTrue(report.has_breaking_changes)

    def test_nested_array_item_property_removed_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "array", "items": {
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}})}})
        cand = spec({"/a": {"get": resp_op({"type": "array", "items": {
            "type": "object", "properties": {"a": {"type": "string"}}}})}})
        report = compare_openapi_specs(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.target), ("property_removed", "response:200[application/json][].b"))
        self.assertTrue(report.has_breaking_changes)

    def test_nested_enum_narrowed_is_breaking(self):
        base = spec({"/a": {"get": resp_op({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off"]}}})}})
        cand = spec({"/a": {"get": resp_op({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on"]}}})}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["enum_narrowed"])
        self.assertTrue(report.has_breaking_changes)

    def test_ref_schemas_are_resolved(self):
        schemas = {"User": {"type": "object", "properties": {"id": {"type": "string"}}}}
        base = spec({"/a": {"get": resp_op({"$ref": "#/components/schemas/User"})}}, schemas=schemas)
        cand_schemas = {"User": {"type": "object", "properties": {}}}
        cand = spec({"/a": {"get": resp_op({"$ref": "#/components/schemas/User"})}}, schemas=cand_schemas)
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["property_removed"])
        self.assertTrue(report.has_breaking_changes)

    def test_ref_parameters_are_resolved(self):
        params = {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}
        base = spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                                    "responses": {}}}}, parameters=params)
        cand_params = {"Limit": {"name": "limit", "in": "query", "required": True,
                                 "schema": {"type": "integer"}}}
        cand = spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                                    "responses": {}}}}, parameters=cand_params)
        report = compare_openapi_specs(base, cand)
        self.assertEqual(kinds(report), ["parameter_became_required"])

    def test_recursive_schema_terminates(self):
        schemas = {"Node": {"type": "object", "properties": {
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}
        base = spec({"/a": {"get": resp_op({"$ref": "#/components/schemas/Node"})}}, schemas=schemas)
        report = compare_openapi_specs(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())

    def test_unresolvable_ref_raises(self):
        base = spec({"/a": {"get": resp_op({"$ref": "#/components/schemas/Missing"})}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, base)


class TestReportContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = spec({"/a": {"get": resp_op({"type": "string"})}})
        report = compare_openapi_specs(doc, copy.deepcopy(doc))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_json_text_input_is_accepted(self):
        doc = spec({"/a": {"get": resp_op({"type": "string"})}})
        report = compare_openapi_specs(json.dumps(doc), json.dumps(spec({})))
        self.assertTrue(report.has_breaking_changes)

    def test_non_mapping_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs([], spec({}))

    def test_changes_are_sorted_and_independent_of_key_order(self):
        base = spec({
            "/z": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}}},
                   "delete": {"responses": {"204": {"description": "gone"}}}},
        })
        cand = spec({"/b": {"get": {"responses": {}}}})
        first = compare_openapi_specs(base, cand)
        reversed_base = json.loads(json.dumps(base, sort_keys=True)[::1])
        second = compare_openapi_specs(reversed_base, cand)
        self.assertEqual(first.changes, second.changes)
        keys = [(c.path, c.method or "", c.target or "", c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.path for c in first.changes], ["/a", "/b", "/z"])
        self.assertEqual([c.kind for c in first.changes], ["path_removed", "path_added", "path_removed"])

    def test_breaking_flag_matches_kind_set(self):
        base = spec({"/a": {"get": resp_op({"type": "integer"})}})
        report = compare_openapi_specs(base, spec({"/a": {"get": resp_op({"type": "string"})}}))
        for change in report.changes:
            self.assertIsInstance(change, ChangeRecord)
            self.assertIs(change.breaking, change.kind in BREAKING_KINDS)
        self.assertEqual(report.breaking_changes, report.changes)

    def test_to_dict_round_trips_verdict(self):
        report = compare_openapi_specs(spec({"/a": {"get": {"responses": {}}}}), spec({}))
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")


if __name__ == "__main__":
    unittest.main()

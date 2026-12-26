import copy
import unittest

from repo_ready.openapi_diff_d26o7b_077 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    Change,
    DiffReport,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _single(report):
    """Return the only change, asserting there is exactly one."""
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})},
            },
        },
    }
)


class TestKindTable(unittest.TestCase):
    def test_every_kind_is_classified_and_sorted(self) -> None:
        self.assertEqual(CHANGE_KINDS, tuple(sorted(BREAKING_KINDS)))
        self.assertTrue(all(isinstance(value, bool) for value in BREAKING_KINDS.values()))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _spec({})
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/users"))

    def test_removed_method_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {}, "delete": {}}})
        candidate = _spec({"/a": {"get": {}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.method, change.breaking), ("operation_removed", "delete", True))

    def test_removed_status_code_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking), ("response_removed", "response 404", True))

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _spec({"/users": {"get": {
            "parameters": BASE["paths"]["/users"]["get"]["parameters"],
            "responses": {"200": _response({"type": "object", "properties": {}})},
        }}})
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual(change.kind, "response_field_removed")
        self.assertEqual(change.target, "response 200 application/json.id")
        self.assertTrue(change.breaking)

    def test_removed_request_field_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_removed", True))

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _spec({"/users": {"get": {"responses": BASE["paths"]["/users"]["get"]["responses"]}}})
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("parameter_removed", "parameter query:limit", True))


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}})
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("parameter_added_required", "parameter query:page", True))

    def test_optional_parameter_made_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_required", True))

    def test_new_required_request_field_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}, "email": {"type": "string"}}, "required": ["email"]})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_field_added_required", "request body application/json.email", True))

    def test_optional_request_field_made_required_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _spec({"/a": {"post": {"requestBody": _body(copy.deepcopy(schema))}}})
        required_schema = copy.deepcopy(schema)
        required_schema["required"] = ["name"]
        candidate = _spec({"/a": {"post": {"requestBody": _body(required_schema)}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_made_required", True))

    def test_request_body_added_as_required_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object"}, required=True)}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_added_required", True))

    def test_request_body_made_required_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object"}, required=False)}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object"}, required=True)}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_required", True))


class TestAdditiveAndHarmless(unittest.TestCase):
    def test_added_path_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/groups"] = {"get": {}}
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.path, change.breaking), ("path_added", "/groups", False))

    def test_added_method_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"] = {}
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.method, change.breaking), ("operation_added", "post", False))

    def test_added_status_code_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["500"] = {"description": "boom"}
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target, change.breaking), ("response_added", "response 500", False))

    def test_added_response_property_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["name"] = {"type": "string"}
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_field_added", False))

    def test_added_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_added", False))

    def test_added_optional_request_field_is_not_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_field_added", "request body application/json.nickname", False))

    def test_parameter_made_optional_is_not_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _single(compare_openapi(base, BASE))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_optional", False))

    def test_request_field_made_optional_is_not_breaking(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        base = _spec({"/a": {"post": {"requestBody": _body(schema)}}})
        relaxed = copy.deepcopy(schema)
        del relaxed["required"]
        candidate = _spec({"/a": {"post": {"requestBody": _body(relaxed)}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_made_optional", False))

    def test_request_body_made_optional_is_not_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object"}, required=True)}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object"}, required=False)}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_optional", False))

    def test_response_field_made_required_is_not_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "required"] = ["id"]
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_field_made_required", False))

    def test_response_field_made_optional_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "required"]
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_field_made_optional", True))

    def test_request_enum_gained_value_is_not_breaking(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string", "enum": ["red"]}}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string", "enum": ["red", "blue"]}}]}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_enum_widened", False))

    def test_request_enum_removed_altogether_is_not_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string"}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_enum_removed", "request body application/json.color", False))

    def test_parameter_enum_removed_altogether_is_not_breaking(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string", "enum": ["red"]}}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string"}}]}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_enum_removed", False))


class TestChangedTypeAndEnums(unittest.TestCase):
    def test_parameter_type_changed_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        change = _single(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_type_changed", "parameter query:limit", True))

    def test_request_field_type_changed_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "age": {"type": "integer"}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "age": {"type": "string"}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_type_changed", True))

    def test_response_property_type_changed_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "n": {"type": "integer"}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["n"]["type"] = "number"
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_type_changed", True))

    def test_enum_added_to_parameter_that_had_none_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string"}}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "type": "string", "enum": ["red"]}}]}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_enum_added", "parameter query:c", True))

    def test_enum_added_to_request_field_that_had_none_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string"}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_enum_added", "request body application/json.color", True))

    def test_request_enum_narrowed_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_enum_narrowed", True))

    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off"]}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["state"]["enum"] = ["on"]
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_enum_narrowed", True))

    def test_response_enum_added_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "state": {"type": "string"}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["state"]["enum"] = ["on"]
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_enum_added", True))

    def test_response_enum_widened_is_not_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on"]}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["state"]["enum"] = ["on", "off"]
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_enum_widened", False))

    def test_enum_compares_json_values_not_python_equality(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "enum": [1]}}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "c", "in": "query", "schema": {
            "enum": [True]}}]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual([change.kind for change in report.changes], ["request_enum_narrowed"])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_added_under_array_items(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}}}
        )}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "items"]["properties"]["address"] = {"type": "object", "properties": {"zip": {"type": "string"}}}
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("response_field_added", "response 200 application/json[].address", False))

    def test_deeply_nested_required_field_added_is_breaking(self) -> None:
        def schema(zip_required):
            address = {"type": "object", "properties": {"zip": {"type": "string"}}}
            if zip_required:
                address["required"] = ["zip"]
            return {"type": "object", "properties": {"address": address}}

        base = _spec({"/a": {"post": {"requestBody": _body(schema(False))}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body(schema(True))}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_field_made_required",
                          "request body application/json.address.zip", True))

    def test_nested_removed_field_is_reported_once_at_its_own_level(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}}}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual(change.target, "request body application/json.address.city")
        self.assertTrue(change.breaking)

    def test_nested_enum_narrowed_inside_array_items_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "array", "items": {
            "type": "string", "enum": ["a", "b"]}})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"type": "array", "items": {
            "type": "string", "enum": ["a"]}})}}})
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("request_enum_narrowed", "request body application/json[]", True))

    def test_refs_are_resolved_in_schemas_and_parameters(self) -> None:
        base = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                            "responses": {"200": {"$ref": "#/components/responses/Ok"}}}}},
            components={
                "parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}},
                "responses": {"Ok": _response({"$ref": "#/components/schemas/User"})},
                "schemas": {"User": {"type": "object", "properties": {"id": {"type": "string"}}}},
            },
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["id"]["type"] = "integer"
        change = _single(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.target, change.breaking),
                         ("response_type_changed", "response 200 application/json.id", True))

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/a": {"get": {"responses": {"200": _response({"$ref": "#/components/schemas/Node"})}}}},
                     components={"schemas": {"Node": node}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, candidate)
        self.assertEqual([change.kind for change in report.changes], ["response_field_added"])


class TestGateAndDeterminism(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report, DiffReport((), False))

    def test_additive_only_changes_pass_the_gate(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/groups"] = {"get": {}}
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.changes)
        self.assertFalse(report.has_breaking_changes)

    def test_any_breaking_change_fails_the_gate(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/groups"] = {"get": {}}
        candidate["paths"].pop("/users")
        report = compare_openapi(BASE, candidate)
        self.assertIs(report.has_breaking_changes, True)

    def test_changes_are_sorted_by_path_method_and_target(self) -> None:
        base = _spec({
            "/b": {"get": {}, "post": {}},
            "/a": {"delete": {}, "get": {}},
        })
        candidate = _spec({})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            [(change.path, change.method) for change in report.changes],
            [("/a", ""), ("/b", "")],
        )
        base_ops = _spec({"/a": {"delete": {}, "get": {}, "put": {}}})
        cand_ops = _spec({"/a": {}})
        report = compare_openapi(base_ops, cand_ops)
        self.assertEqual([change.method for change in report.changes], ["get", "put", "delete"])

    def test_output_does_not_depend_on_key_order(self) -> None:
        base = _spec({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        candidate = _spec({"/c": {"get": {}}})
        reordered_base = _spec({"/b": {"get": {}}, "/a": {"post": {}, "get": {}}})
        reordered_candidate = _spec({"/c": {"get": {}}})
        self.assertEqual(compare_openapi(base, candidate), compare_openapi(reordered_base, reordered_candidate))

    def test_change_to_dict(self) -> None:
        change = Change("path_removed", True, "/a", "", "", "path /a was removed")
        self.assertEqual(change.to_dict()["kind"], "path_removed")
        self.assertIs(change.to_dict()["breaking"], True)


class TestErrors(unittest.TestCase):
    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)
        with self.assertRaises(TypeError):
            compare_openapi(BASE, "{}")

    def test_non_local_ref_is_rejected(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/x"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_unresolved_ref_is_rejected(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"$ref": "#/components/responses/Missing"}}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_malformed_path_item_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi(_spec({"/a": []}), _spec({}))


if __name__ == "__main__":
    unittest.main()

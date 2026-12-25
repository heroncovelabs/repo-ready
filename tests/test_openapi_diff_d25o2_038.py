import copy
import unittest

from repo_ready.openapi_diff_d25o2_038 import ChangeRecord, OpenApiDiff, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _user():
    return {
        "type": "object",
        "required": ["id"],
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string"},
            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            },
        },
    }


USER = _user()

BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": _json({"type": "array", "items": _user()})},
            },
            "post": {
                "requestBody": _json(_user()),
                "responses": {"201": _json(_user()), "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json(_user())}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


def _kinds(diff):
    return [(change.path, change.method, change.location, change.kind) for change in diff.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(diff, OpenApiDiff(()))
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_reports_each_method_as_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users/{id}", "get", "", "endpoint_removed"),
                ("/users/{id}", "delete", "", "endpoint_removed"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(diff.changes[0].message, "GET /users/{id}: endpoint was removed")

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.candidate["paths"]["/users/{id}"]["delete"]
        self.candidate["paths"]["/users/{id}"]["patch"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.method, change.kind, change.breaking) for change in diff.changes],
            [("delete", "endpoint_removed", True), ("patch", "endpoint_added", False)],
        )

    def test_new_required_parameter_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameter header:X-Tenant", "required_parameter_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter query:limit", "required_parameter_added")]
        )
        self.assertIn("became required", diff.changes[0].message)

    def test_new_path_parameter_is_always_required(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append({"name": "v", "in": "path"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual([change.kind for change in diff.changes], ["required_parameter_added"])

    def test_new_optional_parameter_is_not_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter query:offset", "optional_parameter_added")]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        self.candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            {**USER, "properties": {**USER["properties"], "nickname": {"type": "string"}}}
        )
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request application/json $.nickname", "optional_field_added")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_response_property_is_not_breaking(self):
        schema = {**USER, "properties": {**USER["properties"], "nickname": {"type": "string"}}}
        self.candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(schema)
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual([change.kind for change in diff.changes], ["response_property_added"])
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = {
            **USER,
            "required": ["id", "name", "email"],
            "properties": {**USER["properties"], "email": {"type": "string"}},
        }
        self.candidate["paths"]["/users"]["post"]["requestBody"] = _json(schema)
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request application/json $.email", "required_field_added"),
                ("/users", "post", "request application/json $.name", "required_field_added"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/json"]["schema"]["properties"]["role"]["enum"] = [
            "admin", "member", "owner",
        ]
        diff = compare_openapi(BASE, self.candidate)
        where = "request application/json $.role"
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in diff.changes],
            [(where, "enum_narrowed", True), (where, "enum_widened", False)],
        )
        self.assertIn("['guest']", diff.changes[0].message)

    def test_introducing_an_enum_narrows_it(self):
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "integer"}
        diff = compare_openapi(base, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter query:limit $", "enum_narrowed")]
        )

    def test_removed_response_property_and_status_are_breaking(self):
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        del responses["201"]["content"]["application/json"]["schema"]["properties"]["name"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in diff.changes],
            [
                ("response 201 application/json $.name", "response_property_removed", True),
                ("response 400", "response_removed", True),
                ("response 409", "response_added", False),
            ],
        )

    def test_nested_schema_diffs_in_objects_and_array_items(self):
        schema = self.candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]
        address = schema["items"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        schema["items"]["properties"]["id"]["type"] = "string"
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]
        nested = body["content"]["application/json"]["schema"]["properties"]["address"]
        nested["required"] = ["street"]
        nested["properties"]["street"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users", "get", "response 200 application/json $[].address.country",
                    "response_property_added",
                ),
                (
                    "/users", "get", "response 200 application/json $[].address.zip",
                    "response_property_removed",
                ),
                ("/users", "get", "response 200 application/json $[].id", "type_changed"),
                (
                    "/users", "post", "request application/json $.address.street",
                    "required_field_added",
                ),
            ],
        )

    def test_local_refs_are_resolved_and_recursive_schemas_terminate(self):
        def document(node_properties):
            return _spec(
                {"/tree": {"post": {
                    "requestBody": {"$ref": "#/components/requestBodies/Tree"},
                    "responses": {"200": _json({"$ref": "#/components/schemas/Node"})},
                }}},
                components={
                    "requestBodies": {"Tree": _json({"$ref": "#/components/schemas/Node"})},
                    "schemas": {"Node": {"type": "object", "properties": node_properties}},
                },
            )

        child = {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}
        base = document({"children": child, "label": {"type": "string"}})
        candidate = document({"children": child, "weight": {"type": "number"}})
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(change.location, change.kind) for change in diff.changes],
            [
                ("request application/json $.weight", "optional_field_added"),
                ("response 200 application/json $.label", "response_property_removed"),
                ("response 200 application/json $.weight", "response_property_added"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_records_are_sorted_independently_of_input_order(self):
        del self.candidate["paths"]["/users/{id}"]["delete"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        self.candidate["paths"]["/admin"] = {"get": {}}
        reordered = {
            **self.candidate,
            "paths": dict(reversed(list(self.candidate["paths"].items()))),
        }
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(diff, compare_openapi(BASE, reordered))
        self.assertEqual(list(diff.changes), sorted(diff.changes, key=ChangeRecord.sort_key))
        self.assertEqual(
            _kinds(diff),
            [
                ("/admin", "get", "", "endpoint_added"),
                ("/users", "get", "parameter query:q", "required_parameter_added"),
                ("/users/{id}", "delete", "", "endpoint_removed"),
            ],
        )
        self.assertEqual(len(diff.breaking_changes), 2)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, "not a spec")

    def test_rejects_malformed_paths(self):
        with self.assertRaises(ValueError):
            compare_openapi(BASE, _spec(["/users"]))


if __name__ == "__main__":
    unittest.main()

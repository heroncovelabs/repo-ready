import copy
import unittest

from repo_ready.openapi_diff_d24e1_383 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)

JSON = "application/json"


def _spec(paths, schemas=None):
    spec = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if schemas is not None:
        spec["components"] = {"schemas": schemas}
    return spec


def _json(schema):
    return {"content": {JSON: {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
    },
    schemas={
        "User": {
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": {"type": "string"},
                "name": {"type": "string"},
                "profile": {
                    "type": "object",
                    "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                },
            },
        }
    },
)


def _kinds(diff):
    return [(change.kind, change.severity) for change in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.user = self.candidate["components"]["schemas"]["User"]
        self.body = self.paths["/users"]["post"]["requestBody"]["content"][JSON]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/users/{id}"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            diff.changes,
            (ChangeRecord("/users/{id}", "", "", "path_removed", BREAKING,
                          "path /users/{id} was removed"),),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users/{id}"]["delete"]
        self.paths["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("operation_removed", BREAKING), ("operation_added", NON_BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_is_not_breaking(self):
        self.paths["/teams"] = {"get": {"responses": {"200": {}}}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("path_added", NON_BREAKING)])
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in diff.changes],
            [
                ("responses[400]", "response_status_removed", BREAKING),
                ("responses[409]", "response_status_added", NON_BREAKING),
            ],
        )

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, self.candidate)
        (change,) = diff.changes
        self.assertEqual(change.kind, "required_parameter_added")
        self.assertEqual(change.location, "parameters[header.tenant]")
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("parameter_became_required", BREAKING)])

    def test_new_optional_parameter_is_not_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("optional_parameter_added", NON_BREAKING)])
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        self.body["properties"]["email"] = {"type": "string"}
        self.body["required"] = ["name", "email", "role"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in diff.changes],
            [
                ("requestBody[application/json].email", "required_request_field_added"),
                ("requestBody[application/json].role", "request_field_became_required"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self):
        self.body["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            sorted(_kinds(diff)),
            [("optional_request_field_added", NON_BREAKING)]
            + [("response_property_added", NON_BREAKING)] * 3,
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self):
        self.body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.severity, c.message) for c in diff.changes],
            [
                ("enum_narrowed", BREAKING,
                 "requestBody[application/json].role enum no longer allows 'guest'"),
                ("enum_widened", NON_BREAKING,
                 "requestBody[application/json].role enum now also allows 'owner'"),
            ],
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in diff.changes],
            [
                ("/users", "get", "responses[200][application/json][].profile.avatar"),
                ("/users", "post", "responses[201][application/json].profile.avatar"),
                ("/users/{id}", "get", "responses[200][application/json].profile.avatar"),
            ],
        )
        self.assertTrue(all(c.kind == "response_property_removed" for c in diff.changes))
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_request_field_changes(self):
        address = self.body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in diff.changes],
            [
                ("requestBody[application/json].address.city", "type_changed"),
                ("requestBody[application/json].address.zip", "required_request_field_added"),
            ],
        )

    def test_recursive_schemas_terminate(self):
        ref = {"$ref": "#/components/schemas/Node"}
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": ref}},
        }
        base = _spec({"/tree": {"get": {"responses": {"200": _json(ref)}}}},
                     schemas={"Node": node})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(_kinds(diff), [("response_property_added", NON_BREAKING)])

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/users/{id}"]
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.body["properties"]["nickname"] = {"type": "string"}
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "optional_request_field_added"),
                ("/users/{id}", "", "path_removed"),
            ],
        )
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(len(payload["changes"]), 3)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", BASE)


if __name__ == "__main__":
    unittest.main()

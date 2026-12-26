import copy
import unittest

from repo_ready.openapi_diff_d26o8b_062 import (
    BREAKING,
    NON_BREAKING,
    Change,
    compare_openapi,
)


def _json(schema):
    return {"application/json": {"schema": schema}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": _json(
                            {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                        ),
                    },
                },
            },
            "post": {
                "requestBody": {
                    "content": _json(
                        {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": {"type": "string"},
                                "role": {"type": "string", "enum": ["admin", "member"]},
                                "address": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string"},
                                        "zip": {"type": "string"},
                                    },
                                },
                            },
                        }
                    )
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"nickname": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(diff):
    return [(change.kind, change.path, change.method, change.location) for change in diff.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]

    def _post_schema(self):
        return self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("path_removed", "/health", "", "")])
        self.assertEqual(diff.changes[0].severity, BREAKING)
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self):
        self.paths["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.paths["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("operation_added", "/health", "head", ""), ("path_added", "/teams", "", "")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.severity, change.location) for change in diff.changes],
            [
                ("response_removed", BREAKING, "response.400"),
                ("response_added", NON_BREAKING, "response.409"),
            ],
        )

    def test_newly_required_parameter_is_breaking(self):
        params = self.paths["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("parameter_required", "/users", "get", "header.X-Tenant"),
                ("parameter_required", "/users", "get", "query.limit"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("parameter_added", "/users", "get", "query.offset")])
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_ref_is_resolved(self):
        self.candidate["components"]["parameters"] = {
            "Tenant": {"name": "tenant", "in": "query", "required": True}
        }
        self.paths["/health"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Tenant"}]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("parameter_required", "/health", "get", "query.tenant")])

    def test_additive_optional_request_field_is_non_breaking(self):
        self._post_schema()["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("request_field_added", "/users", "post", "request.application/json.nickname")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = self._post_schema()
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age", "role"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.location) for change in diff.changes],
            [
                ("request_field_required", "request.application/json.age"),
                ("request_field_required", "request.application/json.role"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("request_body_required", "/users", "post", "request")])

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self._post_schema()["properties"]["role"]["enum"] = ["member", "guest"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.severity) for change in diff.changes],
            [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)],
        )
        self.assertIn("'admin'", diff.changes[0].message)

    def test_nested_request_schema_diff(self):
        address = self._post_schema()["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["zip"] = {"type": "integer"}
        diff = compare_openapi(BASE, self.candidate)
        prefix = "request.application/json.address"
        self.assertEqual(
            [(change.kind, change.severity, change.location) for change in diff.changes],
            [
                ("request_field_required", BREAKING, f"{prefix}.city"),
                ("request_field_added", NON_BREAKING, f"{prefix}.country"),
                ("type_changed", BREAKING, f"{prefix}.zip"),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self):
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["nickname"]
        user["properties"]["created"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        prefix = "response.200.application/json[]"
        self.assertEqual(
            [(change.kind, change.severity, change.location) for change in diff.changes],
            [
                ("response_property_added", NON_BREAKING, f"{prefix}.created"),
                ("response_property_removed", BREAKING, f"{prefix}.profile.nickname"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [change.location for change in diff.changes],
            ["response.200.application/json[].email"],
        )

    def test_changes_are_sorted_deterministically(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        self.paths["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        self._post_schema()["properties"]["role"]["enum"] = ["member"]
        first = compare_openapi(BASE, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = compare_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method) for change in first.changes],
            [("/health", ""), ("/users", "get"), ("/users", "post"), ("/users/{id}", "get")],
        )

    def test_breaking_and_non_breaking_partitions(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual([c.kind for c in diff.breaking], ["path_removed"])
        self.assertEqual([c.kind for c in diff.non_breaking], ["parameter_added"])
        self.assertEqual(
            diff.changes[0].to_dict(),
            {
                "severity": BREAKING,
                "kind": "path_removed",
                "path": "/health",
                "method": "",
                "location": "",
                "message": "path /health was removed",
            },
        )
        self.assertIsInstance(diff.changes[0], Change)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, "not a spec")


if __name__ == "__main__":
    unittest.main()

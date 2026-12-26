import copy
import unittest

from repo_ready.openapi_diff_d26o8b_038 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                    "address": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                                    },
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["email"],
                        "properties": {
                            "email": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "profile": {
                                "type": "object",
                                "properties": {"bio": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def users(self, method):
        return self.candidate["paths"]["/users"][method]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_reports_each_operation_as_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "delete", "", "endpoint_removed", BREAKING),
                ("/users/{id}", "get", "", "endpoint_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_added_method_is_not(self):
        paths = self.candidate["paths"]
        paths["/users/{id}"]["patch"] = paths["/users/{id}"].pop("delete")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "delete", "", "endpoint_removed", BREAKING),
                ("/users/{id}", "patch", "", "endpoint_added", NON_BREAKING),
            ],
        )

    def test_added_endpoint_is_non_breaking(self):
        self.candidate["paths"]["/teams"] = {"get": {}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/teams", "get", "", "endpoint_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.users("get")["parameters"].append({"name": "tenant", "in": "header", "required": True})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.users("get")["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self):
        self.users("get")["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.offset", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_refs_are_resolved(self):
        self.candidate["components"] = {
            "parameters": {"Tenant": {"name": "tenant", "in": "query", "required": True}}
        }
        self.users("get")["parameters"].append({"$ref": "#/components/parameters/Tenant"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(result.changes[0].kind, "required_parameter_added")

    def test_additive_optional_request_field_is_non_breaking(self):
        self.users("post")["requestBody"]["content"]["application/json"]["schema"]["properties"]["nickname"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users",
                    "post",
                    "requestBody.application/json.nickname",
                    "optional_request_field_added",
                    NON_BREAKING,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = self.users("post")["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["password"] = {"type": "string"}
        schema["required"] = ["email", "password", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody.application/json.password", "required_request_field_added", BREAKING),
                ("/users", "post", "requestBody.application/json.role", "request_field_became_required", BREAKING),
            ],
        )

    def test_narrowed_request_enum_is_breaking_widened_is_not(self):
        role = self.users("post")["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody.application/json.role", "enum_narrowed", BREAKING),
                ("/users", "post", "requestBody.application/json.role", "enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_removed_response_status_is_breaking_added_is_not(self):
        responses = self.users("post")["responses"]
        responses["409"] = responses.pop("400")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "responses.400", "response_status_removed", BREAKING),
                ("/users", "post", "responses.409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_nested_response_property_diffs(self):
        item = self.users("get")["responses"]["200"]["content"]["application/json"]["schema"]["items"]
        address = item["properties"]["address"]["properties"]
        del address["zip"]
        address["country"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        prefix = "responses.200.application/json[]"
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", f"{prefix}.address.country", "response_property_added", NON_BREAKING),
                ("/users", "get", f"{prefix}.address.zip", "response_property_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_request_field_and_type_change(self):
        schema = self.users("post")["requestBody"]["content"]["application/json"]["schema"]
        profile = schema["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["required"] = ["avatar"]
        profile["properties"]["bio"] = {"type": "integer"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody.application/json.profile.avatar", "required_request_field_added", BREAKING),
                ("/users", "post", "requestBody.application/json.profile.bio", "type_changed", BREAKING),
            ],
        )

    def test_schema_refs_and_recursive_schemas(self):
        node = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
            },
        }
        base = _spec({"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}})
        base["components"] = {"schemas": {"Node": node}}
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["name"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [("/tree", "get", "responses.200.application/json.name", "response_property_removed", BREAKING)],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/users/{id}"]["delete"]
        self.users("get")["parameters"].append({"name": "tenant", "in": "header", "required": True})
        self.candidate["paths"]["/accounts"] = {"post": {}}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/accounts", "/users", "/users/{id}"])
        self.assertIsInstance(first.changes[0], Change)

    def test_rejects_non_mapping_and_external_refs(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        self.users("get")["parameters"].append({"$ref": "other.yaml#/Param"})
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()

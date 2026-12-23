import copy
import unittest

from repo_ready.openapi_diff_m23_c08 import ChangeRecord, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}},
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    },
                },
            },
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            },
        }
    },
)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_endpoint_is_breaking_and_added_is_not(self):
        del self.candidate["paths"]["/users/{id}"]["delete"]
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "get", "", "endpoint_added", False),
                ("/users/{id}", "delete", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_path_removes_every_method(self):
        del self.candidate["paths"]["/users"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "", "endpoint_removed", True),
                ("/users", "post", "", "endpoint_removed", True),
            ],
        )

    def test_removed_response_status_code_is_breaking(self):
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "responses/400", "response_removed", True),
                ("/users", "post", "responses/409", "response_added", False),
            ],
        )

    def test_new_required_parameter_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters/header/tenant", "parameter_added", True)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_parameter_becoming_required_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters/query/limit", "parameter_required_added", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters/query/offset", "parameter_added", False)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_level_parameter_is_breaking(self):
        self.candidate["paths"]["/users/{id}"]["parameters"] = []
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "delete", "parameters/path/id", "parameter_removed", True),
                ("/users/{id}", "get", "parameters/path/id", "parameter_removed", True),
            ],
        )

    def test_additive_optional_request_field_is_not_breaking(self):
        new_user = self.candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody/application/json/properties/nickname",
                    "property_added", False,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        new_user = self.candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["email"] = {"type": "string"}
        new_user["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody/application/json/properties/email", "property_added", True),
                ("/users", "post", "requestBody/application/json/properties/role", "required_added", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self):
        role = self.candidate["components"]["schemas"]["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member"]
        narrowed = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(narrowed),
            [("/users", "post", "requestBody/application/json/properties/role", "enum_narrowed", True)],
        )
        self.assertIn('"guest"', narrowed.changes[0].message)

        role["enum"] = ["admin", "member", "guest", "owner"]
        widened = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(widened),
            [("/users", "post", "requestBody/application/json/properties/role", "enum_widened", False)],
        )

    def test_removed_response_property_is_breaking(self):
        del self.candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "responses/200/application/json/items/properties/name",
                    "property_removed", True,
                )
            ],
        )

    def test_added_response_property_is_not_breaking(self):
        self.candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(len(result.changes), 1)
        self.assertEqual(result.changes[0].kind, "property_added")
        self.assertFalse(result.has_breaking_changes)

    def test_nested_schema_diffs(self):
        address = self.candidate["components"]["schemas"]["User"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        profile = self.candidate["components"]["schemas"]["NewUser"]["properties"]["profile"]
        profile["properties"]["bio"] = {"type": "integer"}
        profile["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "responses/200/application/json/items/properties/address/properties/country",
                    "property_added", False,
                ),
                (
                    "/users", "get", "responses/200/application/json/items/properties/address/properties/zip",
                    "property_removed", True,
                ),
                (
                    "/users", "post", "requestBody/application/json/properties/profile/properties/avatar",
                    "property_added", False,
                ),
                (
                    "/users", "post", "requestBody/application/json/properties/profile/properties/bio",
                    "type_changed", True,
                ),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        result = diff_openapi(base, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "requestBody", "request_body_required_added", True)]
        )

    def test_recursive_refs_terminate(self):
        base = _spec(
            {"/tree": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            components={"schemas": {"Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/components/schemas/Node"}, "label": {"type": "string"}},
            }}},
        )
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes], ["responses/200/application/json/properties/label"]
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        del self.candidate["components"]["schemas"]["User"]["properties"]["name"]
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        self.assertTrue(first.to_dict()["has_breaking_changes"])

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


if __name__ == "__main__":
    unittest.main()

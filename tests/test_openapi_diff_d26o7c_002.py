import copy
import unittest

from repo_ready.openapi_diff_d26o7c_002 import (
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
                                "required": ["id"],
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    **_json({"$ref": "#/components/schemas/NewUser"}),
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "address": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "zip": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.kind, change.severity, change.method, change.location) for change in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    @property
    def new_user(self):
        return self.candidate["components"]["schemas"]["NewUser"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            result.changes,
            (Change("endpoint_removed", BREAKING, "/users/{id}", "", "", "path /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.candidate["paths"]["/users/{id}"]["delete"]
        self.candidate["paths"]["/users/{id}"]["patch"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("operation_removed", BREAKING, "delete", ""),
                ("operation_added", NON_BREAKING, "patch", ""),
            ],
        )

    def test_added_path_is_non_breaking(self):
        self.candidate["paths"]["/health"] = {"get": {}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("endpoint_added", NON_BREAKING, "", "")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_status_removed", BREAKING, "post", "response.400"),
                ("response_status_added", NON_BREAKING, "post", "response.409"),
            ],
        )

    def test_newly_required_parameter_is_breaking(self):
        parameters = self.candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "tenant", "in": "header", "required": True})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", BREAKING, "get", "parameter.header.tenant"),
                ("parameter_became_required", BREAKING, "get", "parameter.query.limit"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_added_is_non_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("optional_parameter_added", NON_BREAKING, "get", "parameter.query.offset")]
        )

    def test_additive_optional_fields_are_non_breaking(self):
        self.new_user["properties"]["nickname"] = {"type": "string"}
        item = self.candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        item["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_field_added", NON_BREAKING, "get", "response.200.application/json[].email"),
                ("request_field_added", NON_BREAKING, "post", "request.application/json.nickname"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.new_user["properties"]["email"] = {"type": "string"}
        self.new_user["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_request_field_added", BREAKING, "post", "request.application/json.email"),
                ("request_field_became_required", BREAKING, "post", "request.application/json.role"),
            ],
        )

    def test_nested_request_schema_diffs(self):
        address = self.new_user["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("type_changed", BREAKING, "post", "request.application/json.address.city"),
                ("request_field_added", NON_BREAKING, "post", "request.application/json.address.country"),
                ("request_field_became_required", BREAKING, "post", "request.application/json.address.zip"),
            ],
        )

    def test_nested_removed_response_property_is_breaking(self):
        item = self.candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del item["properties"]["name"]
        item["required"] = []
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_field_became_optional", BREAKING, "get", "response.200.application/json[].id"),
                ("response_field_removed", BREAKING, "get", "response.200.application/json[].name"),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_request_enum_is_not(self):
        role = self.new_user["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("enum_narrowed", BREAKING, "post", "request.application/json.role"),
                ("enum_widened", NON_BREAKING, "post", "request.application/json.role"),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_request_body_becoming_required_is_breaking(self):
        base = _spec({"/items": {"put": {"requestBody": _json({"type": "object"})}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["put"]["requestBody"]["required"] = True
        result = diff_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("request_body_became_required", BREAKING, "put", "request")])

    def test_changes_are_sorted_deterministically(self):
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/a"] = {}
        self.new_user["required"] = ["name", "role"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        first = diff_openapi(BASE, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method, change.kind) for change in first.changes],
            [
                ("/a", "", "endpoint_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "request_field_became_required"),
                ("/users/{id}", "", "endpoint_removed"),
            ],
        )

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_unresolved_ref(self):
        del self.candidate["components"]["schemas"]["NewUser"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()

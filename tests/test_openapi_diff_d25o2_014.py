import copy
import unittest

from repo_ready.openapi_diff_d25o2_014 import Change, DiffResult, diff_openapi

JSON = "application/json"


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {JSON: {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                    "status": {"type": "string", "enum": ["active", "banned"]},
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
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
                            "street": {"type": "string"},
                            "zip": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(c.kind, c.path, c.method, c.location, c.breaking) for c in result.changes]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.new_user = self.candidate["components"]["schemas"]["NewUser"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, DiffResult((), False))

    def test_removed_path_and_operation_are_breaking(self):
        del self.paths["/health"]
        del self.paths["/users/{id}"]["delete"]
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [
                ("path_removed", "/health", None, "", True),
                ("operation_removed", "/users/{id}", "delete", "", True),
            ],
        )

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("response_removed", "/users", "post", "response 400", True)]
        )

    def test_added_path_operation_and_status_are_not_breaking(self):
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        self.paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, self.candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            [c.kind for c in result.changes],
            ["operation_added", "path_added", "response_added"],
        )

    def test_newly_required_parameters_are_breaking(self):
        get = self.paths["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "sort", "in": "query"},
        ]
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", "/users", "get", "parameter header:X-Tenant", True),
                ("parameter_became_required", "/users", "get", "parameter query:limit", True),
                ("optional_parameter_added", "/users", "get", "parameter query:sort", False),
            ],
        )

    def test_path_parameters_are_always_required(self):
        self.paths["/health"]["get"]["parameters"] = [{"name": "probe", "in": "path"}]
        result = diff_openapi(BASE, self.candidate)
        self.assertIn(
            ("required_parameter_added", "/health", "get", "parameter path:probe", True),
            _kinds(result),
        )

    def test_additive_optional_request_field_is_not_breaking(self):
        self.new_user["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [("optional_request_field_added", "/users", "post",
              f"request {JSON} $.nickname", False)],
        )

    def test_newly_required_request_fields_are_breaking(self):
        self.new_user["properties"]["email"] = {"type": "string"}
        self.new_user["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [
                ("required_request_field_added", "/users", "post",
                 f"request {JSON} $.email", True),
                ("request_field_became_required", "/users", "post",
                 f"request {JSON} $.role", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("request_body_became_required", "/users", "post", "request", True)]
        )

    def test_narrowed_enum_is_breaking_and_widened_request_enum_is_not(self):
        self.new_user["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        location = f"request {JSON} $.role"
        self.assertEqual(
            _kinds(result),
            [
                ("enum_narrowed", "/users", "post", location, True),
                ("enum_widened", "/users", "post", location, False),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_nested_request_schema_diffs(self):
        address = self.new_user["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["zip"] = {"type": "integer"}
        address["properties"]["geo"] = {
            "type": "object",
            "properties": {"lat": {"type": "number"}},
        }
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("optional_request_field_added", "/users", "post",
                 f"request {JSON} $.address.geo", False),
                ("request_field_became_required", "/users", "post",
                 f"request {JSON} $.address.zip", True),
                ("type_changed", "/users", "post", f"request {JSON} $.address.zip", True),
            ],
        )

    def test_nested_response_property_changes(self):
        item = self.paths["/users"]["get"]["responses"]["200"]["content"][JSON]["schema"]["items"]
        del item["properties"]["name"]
        item["properties"]["email"] = {"type": "string"}
        item["properties"]["status"]["enum"] = ["active", "banned", "pending"]
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(result.has_breaking_changes)
        prefix = f"response 200 {JSON} $[]"
        self.assertEqual(
            _kinds(result),
            [
                ("response_property_added", "/users", "get", f"{prefix}.email", False),
                ("response_property_removed", "/users", "get", f"{prefix}.name", True),
                ("enum_widened", "/users", "get", f"{prefix}.status", True),
            ],
        )

    def test_recursive_ref_schemas_terminate(self):
        ref = {"$ref": "#/components/schemas/Node"}
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": ref}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json(ref)}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [("response_property_added", "/tree", "get", f"response 200 {JSON} $.label", False)],
        )

    def test_result_is_deterministic_regardless_of_key_order(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        self.new_user["properties"]["nickname"] = {"type": "string"}
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        first = diff_openapi(BASE, self.candidate)
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual([c.path for c in first.changes], ["/health", "/users", "/users"])
        self.assertEqual(first.breaking(), first.changes[:2])

    def test_change_to_dict(self):
        change = Change("path_removed", "/x", None, "", True, "path /x was removed")
        self.assertEqual(
            change.to_dict(),
            {"kind": "path_removed", "path": "/x", "method": None, "location": "",
             "breaking": True, "message": "path /x was removed"},
        )

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        with self.assertRaises(ValueError):
            diff_openapi(BASE, _spec({"/users": "nope"}))
        bad_ref = copy.deepcopy(BASE)
        bad_ref["paths"]["/users"]["post"]["requestBody"] = {"$ref": "other.yaml#/Body"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, bad_ref)


if __name__ == "__main__":
    unittest.main()

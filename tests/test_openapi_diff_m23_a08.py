import copy
import unittest

from repo_ready.openapi_diff_m23_a08 import diff_openapi


def _spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "profile": {"type": "object", "properties": {
                                    "name": {"type": "string"}}},
                            },
                        }}}},
                        "404": {"description": "nf"},
                    },
                },
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["a", "b", "c"]},
                            "address": {"type": "object", "properties": {
                                "zip": {"type": "string"}}},
                        },
                    }}}},
                    "responses": {"201": {"description": "ok"}},
                },
            },
            "/items": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
    }


def _kinds(diff):
    return {(c.path, c.method, c.kind, c.location, c.breaking) for c in diff.changes}


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(_spec(), _spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removals_breaking(self):
        c = _spec()
        del c["paths"]["/items"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        d = diff_openapi(_spec(), c)
        k = _kinds(d)
        self.assertIn(("/items", "", "path_removed", "", True), k)
        self.assertIn(("/users", "post", "operation_removed", "", True), k)
        self.assertIn(("/users", "get", "response_status_removed", "response.404", True), k)
        self.assertTrue(d.has_breaking_changes)

    def test_new_required_param(self):
        c = _spec()
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True})
        d = diff_openapi(_spec(), c)
        self.assertIn(("/users", "get", "required_parameter_added", "header.tenant", True), _kinds(d))
        self.assertTrue(d.has_breaking_changes)

    def test_optional_param_and_became_required(self):
        c = _spec()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        d = diff_openapi(_spec(), c)
        self.assertFalse(d.has_breaking_changes)
        c["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        d = diff_openapi(_spec(), c)
        self.assertIn(("/users", "get", "parameter_became_required", "query.limit", True), _kinds(d))

    def test_additive_optional_non_breaking(self):
        c = _spec()
        schema = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nick"] = {"type": "string"}
        c["paths"]["/new"] = {"get": {"responses": {"200": {"description": "x"}}}}
        c["paths"]["/users"]["get"]["responses"]["500"] = {"description": "e"}
        d = diff_openapi(_spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertTrue(d.changes)

    def test_required_request_field_and_enum(self):
        c = _spec()
        schema = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        schema["properties"]["role"]["enum"] = ["a"]
        k = _kinds(diff_openapi(_spec(), c))
        self.assertIn(("/users", "post", "request_field_added_required", "request.age", True), k)
        self.assertIn(("/users", "post", "enum_narrowed", "request.role", True), k)

    def test_enum_widened_not_breaking(self):
        c = _spec()
        schema = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"].append("d")
        self.assertFalse(diff_openapi(_spec(), c).has_breaking_changes)

    def test_nested_diffs(self):
        c = _spec()
        s = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del s["properties"]["profile"]["properties"]["name"]
        post = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        post["properties"]["address"]["properties"]["city"] = {"type": "string"}
        post["properties"]["address"]["required"] = ["city"]
        k = _kinds(diff_openapi(_spec(), c))
        self.assertIn(("/users", "get", "response_property_removed", "response.200.profile.name", True), k)
        self.assertIn(("/users", "post", "request_field_added_required", "request.address.city", True), k)

    def test_ref_resolution(self):
        a = copy.deepcopy(_spec())
        b = copy.deepcopy(_spec())
        for doc in (a, b):
            doc["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
                "$ref": "#/components/schemas/U"}
            doc["components"] = {"schemas": {"U": {"properties": {"id": {}, "x": {}}}}}
        del b["components"]["schemas"]["U"]["properties"]["x"]
        k = _kinds(diff_openapi(a, b))
        self.assertIn(("/users", "get", "response_property_removed", "response.200.x", True), k)

    def test_deterministic_sorted(self):
        c = _spec()
        del c["paths"]["/items"]
        del c["paths"]["/users"]["post"]
        d1 = diff_openapi(_spec(), c)
        d2 = diff_openapi(_spec(), c)
        self.assertEqual(d1, d2)
        keys = [x.sort_key() for x in d1.changes]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()

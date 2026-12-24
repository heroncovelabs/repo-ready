import copy
import unittest

from repo_ready.openapi_diff_m23_d08 import diff_openapi


def base_doc():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "q", "in": "query"}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "owner": {"type": "object", "properties": {
                                    "name": {"type": "string"}}},
                            }}}}},
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["a", "b"]},
                            "address": {"type": "object", "properties": {
                                "zip": {"type": "string"}}},
                        }}}}},
                    "responses": {"201": {}},
                },
            },
            "/old": {"get": {"responses": {"200": {}}}},
        },
    }


def kinds(result):
    return {(c.path, c.method, c.kind, c.location) for c in result.changes}


class TestDiff(unittest.TestCase):
    def test_identical(self):
        r = diff_openapi(base_doc(), base_doc())
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals_breaking(self):
        c = base_doc()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        r = diff_openapi(base_doc(), c)
        self.assertTrue(r.has_breaking_changes)
        k = kinds(r)
        self.assertIn(("/old", "", "path_removed", ""), k)
        self.assertIn(("/users", "post", "operation_removed", ""), k)
        self.assertIn(("/users", "get", "response_removed", "response:404"), k)

    def test_new_required_param(self):
        c = base_doc()
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "k", "in": "header", "required": True})
        c["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        r = diff_openapi(base_doc(), c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            [x.location for x in r.changes if x.kind == "required_parameter_added"],
            ["parameter:header:k", "parameter:query:q"])

    def test_optional_param_and_field_additive(self):
        c = base_doc()
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "k", "in": "query"})
        props = c["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]
        props["nick"] = {"type": "string"}
        r = diff_openapi(base_doc(), c)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(r.changes), 2)

    def test_required_request_field_and_enum(self):
        c = base_doc()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        s["required"] = ["name", "role"]
        s["properties"]["role"]["enum"] = ["a"]
        k = kinds(diff_openapi(base_doc(), c))
        self.assertIn(("/users", "post", "request_required_field_added",
                       "requestBody:application/json.role"), k)
        self.assertIn(("/users", "post", "request_enum_narrowed",
                       "requestBody:application/json.role"), k)

    def test_nested_schema(self):
        c = base_doc()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        s["properties"]["address"]["required"] = ["zip"]
        s["properties"]["address"]["properties"]["city"] = {"type": "string"}
        r = diff_openapi(base_doc(), c)
        k = {(x.kind, x.location) for x in r.changes}
        self.assertIn(("request_required_field_added",
                       "requestBody:application/json.address.zip"), k)
        self.assertIn(("request_property_added",
                       "requestBody:application/json.address.city"), k)

    def test_response_property_removed_nested_and_ref(self):
        b = base_doc()
        c = base_doc()
        del c["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["owner"]["properties"]["name"]
        r = diff_openapi(b, c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(r.changes[0].kind, "response_property_removed")
        self.assertTrue(r.changes[0].location.endswith(".owner.name"))
        # $ref resolution
        b2 = {"paths": {"/x": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/S"}}}}}}}},
            "components": {"schemas": {"S": {"properties": {"a": {}}}}}}
        c2 = copy.deepcopy(b2)
        c2["components"]["schemas"]["S"]["properties"] = {}
        self.assertTrue(diff_openapi(b2, c2).has_breaking_changes)

    def test_deterministic_order(self):
        c = base_doc()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        r1 = diff_openapi(base_doc(), c)
        r2 = diff_openapi(base_doc(), copy.deepcopy(c))
        self.assertEqual(r1, r2)
        self.assertEqual([x.path for x in r1.changes], ["/old", "/users"])


if __name__ == "__main__":
    unittest.main()

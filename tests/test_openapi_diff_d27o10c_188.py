import copy
import unittest

from repo_ready.openapi_diff_d27o10c_188 import diff_openapi


def base():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "q", "in": "query"}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"},
                                           "meta": {"type": "object", "properties": {"a": {"type": "string"}}}},
                        }}}},
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object",
                        "required": ["name"],
                        "properties": {"name": {"type": "string"},
                                       "role": {"type": "string", "enum": ["a", "b"]}},
                    }}}},
                    "responses": {"201": {}},
                },
            },
            "/old": {"get": {"responses": {"200": {}}}},
        },
    }


def kinds(d):
    return {(c.path, c.method, c.kind, c.location): c.breaking for c in d.changes}


class TestDiff(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(base(), base())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removals(self):
        c = base()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        k = kinds(diff_openapi(base(), c))
        self.assertTrue(k[("/old", None, "path_removed", "")])
        self.assertTrue(k[("/users", "post", "operation_removed", "")])
        self.assertTrue(k[("/users", "get", "response_removed", "response:404")])

    def test_required_param(self):
        c = base()
        c["paths"]["/users"]["get"]["parameters"] = [
            {"name": "q", "in": "query", "required": True},
            {"name": "x", "in": "header", "required": True},
            {"name": "y", "in": "query"},
        ]
        d = diff_openapi(base(), c)
        k = kinds(d)
        self.assertTrue(k[("/users", "get", "required_parameter_added", "parameter:query:q")])
        self.assertTrue(k[("/users", "get", "required_parameter_added", "parameter:header:x")])
        self.assertFalse(k[("/users", "get", "optional_parameter_added", "parameter:query:y")])
        self.assertTrue(d.has_breaking_changes)

    def test_additive_optional_non_breaking(self):
        c = base()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["nick"] = {"type": "string"}
        s["properties"]["role"]["enum"].append("c")
        c["paths"]["/new"] = {"get": {"responses": {"200": {}}}}
        c["paths"]["/users"]["get"]["responses"]["500"] = {}
        d = diff_openapi(base(), c)
        self.assertTrue(d.changes)
        self.assertFalse(d.has_breaking_changes)

    def test_new_required_field_and_enum_narrow(self):
        c = base()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["age"] = {"type": "integer"}
        s["required"].append("age")
        s["properties"]["role"]["enum"] = ["a"]
        k = kinds(diff_openapi(base(), c))
        loc = "request:application/json"
        self.assertTrue(k[("/users", "post", "required_field_added", loc + ".age")])
        self.assertTrue(k[("/users", "post", "enum_narrowed", loc + ".role")])

    def test_nested_response_property_removed_and_ref(self):
        b = base()
        b["components"] = {"schemas": {"M": {"type": "object", "properties": {"a": {"type": "string"}}}}}
        b["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["meta"] = {"$ref": "#/components/schemas/M"}
        c = copy.deepcopy(b)
        c["components"]["schemas"]["M"]["properties"] = {}
        d = diff_openapi(b, c)
        k = kinds(d)
        self.assertTrue(k[("/users", "get", "response_property_removed", "response:200:application/json.meta.a")])
        self.assertTrue(d.has_breaking_changes)

    def test_deterministic(self):
        c = base()
        del c["paths"]["/old"]
        self.assertEqual(diff_openapi(base(), c), diff_openapi(base(), c))
        ch = diff_openapi(base(), {"paths": {}}).changes
        self.assertEqual([x.path for x in ch], sorted(x.path for x in ch))


if __name__ == "__main__":
    unittest.main()

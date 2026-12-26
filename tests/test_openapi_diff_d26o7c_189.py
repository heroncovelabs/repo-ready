import copy
import unittest

from repo_ready.openapi_diff_d26o7c_189 import diff_openapi


def spec():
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
                                "profile": {"type": "object", "properties": {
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
            "/items": {"get": {"responses": {"200": {}}}},
        },
    }


def kinds(d):
    return [(c.kind, c.breaking) for c in d.changes]


class T(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removals(self):
        c = spec()
        del c["paths"]["/items"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(sorted(k for k, _ in kinds(d)),
                         ["endpoint_removed", "method_removed", "response_status_removed"])

    def test_required_param(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "k", "in": "header", "required": True})
        d = diff_openapi(spec(), c)
        self.assertEqual(sorted(k for k, _ in kinds(d)),
                         ["parameter_became_required", "required_parameter_added"])
        self.assertTrue(d.has_breaking_changes)

    def test_additive_optional(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "z", "in": "query"})
        post = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        post["properties"]["nick"] = {"type": "string"}
        r = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        r["properties"]["extra"] = {"type": "string"}
        d = diff_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(len(d.changes), 3)

    def test_new_required_field_and_enum(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["required"].append("role")
        s["properties"]["role"]["enum"] = ["a"]
        s["properties"]["tag"] = {"type": "string"}
        s["required"].append("tag")
        d = diff_openapi(spec(), c)
        self.assertEqual(sorted(k for k, _ in kinds(d)),
                         ["enum_narrowed", "request_field_became_required",
                          "request_required_field_added"])

    def test_nested(self):
        c = spec()
        r = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del r["properties"]["profile"]["properties"]["name"]
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["address"]["properties"]["city"] = {"type": "string"}
        d = diff_openapi(spec(), c)
        by = {c.kind: c for c in d.changes}
        self.assertIn(".profile.name", by["response_property_removed"].location)
        self.assertTrue(by["response_property_removed"].breaking)
        self.assertFalse(by["request_optional_field_added"].breaking)
        self.assertTrue(by["request_optional_field_added"].location.endswith("address.city"))

    def test_ref_and_deterministic(self):
        b = spec()
        b["components"] = {"parameters": {"L": {"name": "l", "in": "query"}}}
        b["paths"]["/items"]["get"]["parameters"] = [{"$ref": "#/components/parameters/L"}]
        c = copy.deepcopy(b)
        c["components"]["parameters"]["L"]["required"] = True
        d1, d2 = diff_openapi(b, c), diff_openapi(b, c)
        self.assertEqual(d1, d2)
        self.assertEqual(kinds(d1), [("parameter_became_required", True)])
        self.assertEqual(list(d1.changes), sorted(d1.changes, key=lambda x: x._key()))


if __name__ == "__main__":
    unittest.main()

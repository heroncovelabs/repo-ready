import copy
import unittest

from repo_ready.openapi_diff_d27o9a_062 import diff_openapi

JSON = "application/json"


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {JSON: {"schema": {"$ref": "#/components/schemas/Pet"}}}
                        },
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            JSON: {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "kind": {"type": "string", "enum": ["cat", "dog"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"id": {"type": "integer"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {}},
                },
            },
            "/owners": {"get": {"responses": {"200": {}}}},
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
                }
            }
        },
    }


def req_schema(s):
    return s["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]


def kinds(diff):
    return {c.kind for c in diff.changes}


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removed_endpoint_and_method(self):
        c = spec()
        del c["paths"]["/owners"]
        del c["paths"]["/pets"]["post"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(kinds(d), {"path-removed", "method-removed"})

    def test_removed_response_status(self):
        c = spec()
        del c["paths"]["/pets"]["get"]["responses"]["404"]
        d = diff_openapi(spec(), c)
        self.assertIn("response-removed", kinds(d))
        self.assertTrue(d.has_breaking_changes)

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "key", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {"required-parameter-added"})
        self.assertTrue(d.has_breaking_changes)

    def test_additive_optional_non_breaking(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query"})
        c["paths"]["/new"] = {"get": {"responses": {"200": {}}}}
        c["paths"]["/pets"]["get"]["responses"]["500"] = {}
        req_schema(c)["properties"]["nick"] = {"type": "string"}
        d = diff_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(
            kinds(d), {"parameter-added", "path-added", "response-added", "property-added"}
        )

    def test_param_becomes_required(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertIn("parameter-now-required", kinds(diff_openapi(spec(), c)))

    def test_new_required_request_field(self):
        c = spec()
        s = req_schema(c)
        s["properties"]["age"] = {"type": "integer"}
        s["required"].append("age")
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {"required-field-added"})
        self.assertTrue(d.has_breaking_changes)

    def test_enum_narrowed_and_widened(self):
        c = spec()
        req_schema(c)["properties"]["kind"]["enum"] = ["cat"]
        self.assertIn("enum-narrowed", kinds(diff_openapi(spec(), c)))
        req_schema(c)["properties"]["kind"]["enum"] = ["cat", "dog", "fish"]
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {"enum-widened"})
        self.assertFalse(d.has_breaking_changes)

    def test_removed_response_property_via_ref(self):
        c = spec()
        del c["components"]["schemas"]["Pet"]["properties"]["name"]
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {"property-removed"})
        self.assertTrue(d.has_breaking_changes)

    def test_nested_schema_diff(self):
        c = spec()
        req_schema(c)["properties"]["owner"]["properties"]["id"]["type"] = "string"
        d = diff_openapi(spec(), c)
        self.assertEqual(len(d.changes), 1)
        self.assertEqual(d.changes[0].kind, "type-changed")
        self.assertTrue(d.changes[0].location.endswith(".owner.id"))

    def test_deterministic_sorted(self):
        c = spec()
        del c["paths"]["/owners"]
        c["paths"]["/a"] = {}
        del c["paths"]["/pets"]["get"]["responses"]["404"]
        d1 = diff_openapi(spec(), c)
        d2 = diff_openapi(copy.deepcopy(spec()), copy.deepcopy(c))
        self.assertEqual(d1, d2)
        self.assertEqual(list(d1.changes), sorted(d1.changes))
        self.assertIs(d1.has_breaking_changes, True)
        self.assertIs(d1.to_dict()["has_breaking_changes"], True)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()

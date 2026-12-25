import copy
import unittest

from repo_ready.openapi_diff_d25o4_162 import compare_openapi

JSON = "application/json"


def spec():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                JSON: {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "owner": {
                                                "type": "object",
                                                "properties": {"name": {"type": "string"}},
                                            },
                                        },
                                    }
                                }
                            }
                        },
                        "404": {"description": "nf"},
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            JSON: {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "kind": {"type": "string", "enum": ["cat", "dog", "fish"]},
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "ok"}},
                },
            },
            "/owners": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
    }


def kinds(diff):
    return {c.kind for c in diff.changes}


def post_schema(doc):
    return doc["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        d = compare_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removed_endpoint_method_and_response(self):
        c = spec()
        del c["paths"]["/owners"]
        del c["paths"]["/pets"]["post"]
        del c["paths"]["/pets"]["get"]["responses"]["404"]
        d = compare_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(kinds(d), {"endpoint-removed", "method-removed", "response-removed"})

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        d = compare_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn("required-parameter-added", kinds(d))

    def test_param_becomes_required(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertIn("parameter-now-required", kinds(compare_openapi(spec(), c)))

    def test_additive_optional_is_non_breaking(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query"})
        post_schema(c)["properties"]["nick"] = {"type": "string"}
        c["paths"]["/pets"]["get"]["responses"]["500"] = {"description": "err"}
        c["paths"]["/new"] = {"get": {"responses": {}}}
        d = compare_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertIn("optional-field-added", kinds(d))

    def test_new_required_request_field(self):
        c = spec()
        s = post_schema(c)
        s["properties"]["age"] = {"type": "integer"}
        s["required"].append("age")
        d = compare_openapi(spec(), c)
        self.assertIn("required-request-field-added", kinds(d))
        self.assertTrue(d.has_breaking_changes)

    def test_enum_narrowed(self):
        c = spec()
        post_schema(c)["properties"]["kind"]["enum"] = ["cat"]
        d = compare_openapi(spec(), c)
        self.assertIn("enum-narrowed", kinds(d))
        self.assertTrue(d.has_breaking_changes)

    def test_nested_response_property_removed(self):
        c = spec()
        sch = c["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]
        del sch["properties"]["owner"]["properties"]["name"]
        d = compare_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertTrue(
            any(x.kind == "response-property-removed" and x.location.endswith(".owner.name")
                for x in d.changes)
        )

    def test_nested_optional_addition_non_breaking(self):
        c = spec()
        sch = c["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]
        sch["properties"]["owner"]["properties"]["email"] = {"type": "string"}
        d = compare_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(len(d.changes), 1)

    def test_ref_resolution(self):
        base = {
            "paths": {"/a": {"post": {"requestBody": {"content": {JSON: {
                "schema": {"$ref": "#/components/schemas/A"}}}}}}},
            "components": {"schemas": {"A": {"type": "object",
                                             "properties": {"x": {"type": "string"}}}}},
        }
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["A"]["required"] = ["x"]
        self.assertIn("request-field-now-required", kinds(compare_openapi(base, cand)))

    def test_deterministic_sorted(self):
        c = spec()
        del c["paths"]["/owners"]
        del c["paths"]["/pets"]["post"]
        d1, d2 = compare_openapi(spec(), c), compare_openapi(spec(), c)
        self.assertEqual(d1, d2)
        self.assertEqual(list(d1.changes), sorted(d1.changes))
        self.assertIsInstance(d1.has_breaking_changes, bool)


if __name__ == "__main__":
    unittest.main()

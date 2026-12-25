import copy
import unittest

from repo_ready.openapi_diff_d25o5_077 import diff_openapi


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}}},
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": {"type": "string"},
                                "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                                "owner": {"type": "object", "properties": {"id": {"type": "integer"}}},
                            },
                        }}},
                    },
                    "responses": {"201": {}},
                },
            },
            "/owners": {"get": {"responses": {"200": {}}}},
        },
        "components": {"schemas": {"Pet": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
        }}},
    }


def kinds(report):
    return {c.kind for c in report.changes}


def body(s):
    return s["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        r = diff_openapi(spec(), spec())
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removed_endpoint_and_method(self):
        c = spec()
        del c["paths"]["/owners"]
        del c["paths"]["/pets"]["post"]
        r = diff_openapi(spec(), c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(kinds(r), {"endpoint-removed", "operation-removed"})

    def test_removed_response_code(self):
        c = spec()
        del c["paths"]["/pets"]["get"]["responses"]["404"]
        r = diff_openapi(spec(), c)
        self.assertIn("response-removed", kinds(r))
        self.assertTrue(r.has_breaking_changes)

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        r = diff_openapi(spec(), c)
        self.assertEqual(kinds(r), {"required-parameter-added"})
        self.assertTrue(r.has_breaking_changes)

    def test_optional_param_non_breaking(self):
        c = spec()
        c["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query"})
        r = diff_openapi(spec(), c)
        self.assertEqual(kinds(r), {"optional-parameter-added"})
        self.assertFalse(r.has_breaking_changes)

    def test_additive_optional_fields(self):
        c = spec()
        body(c)["properties"]["nick"] = {"type": "string"}
        c["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        c["paths"]["/new"] = {"get": {"responses": {"200": {}}}}
        r = diff_openapi(spec(), c)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(
            kinds(r),
            {"optional-request-property-added", "optional-response-property-added", "endpoint-added"},
        )

    def test_new_required_request_field(self):
        c = spec()
        body(c)["properties"]["tag"] = {"type": "string"}
        body(c)["required"].append("tag")
        r = diff_openapi(spec(), c)
        self.assertEqual(kinds(r), {"required-request-field-added"})
        self.assertTrue(r.has_breaking_changes)

    def test_narrowed_enum(self):
        c = spec()
        body(c)["properties"]["kind"]["enum"] = ["cat"]
        r = diff_openapi(spec(), c)
        self.assertEqual(kinds(r), {"enum-narrowed"})
        self.assertTrue(r.has_breaking_changes)

    def test_widened_request_enum_non_breaking(self):
        c = spec()
        body(c)["properties"]["kind"]["enum"].append("fish")
        self.assertFalse(diff_openapi(spec(), c).has_breaking_changes)

    def test_removed_response_property_via_ref(self):
        c = spec()
        del c["components"]["schemas"]["Pet"]["properties"]["name"]
        r = diff_openapi(spec(), c)
        self.assertEqual(kinds(r), {"response-property-removed"})
        self.assertTrue(r.has_breaking_changes)

    def test_nested_schema_diff(self):
        c = spec()
        owner = body(c)["properties"]["owner"]
        owner["properties"]["email"] = {"type": "string"}
        owner["required"] = ["email"]
        r = diff_openapi(spec(), c)
        self.assertTrue(r.has_breaking_changes)
        self.assertTrue(r.changes[0].location.endswith(".owner.email"))

    def test_type_change(self):
        c = spec()
        c["components"]["schemas"]["Pet"]["properties"]["id"]["type"] = "string"
        self.assertIn("type-changed", kinds(diff_openapi(spec(), c)))

    def test_deterministic_and_no_mutation(self):
        c = spec()
        del c["paths"]["/owners"]
        c["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        orig = copy.deepcopy(c)
        r1, r2 = diff_openapi(spec(), c), diff_openapi(spec(), c)
        self.assertEqual(r1, r2)
        locs = [x.location for x in r1.changes]
        self.assertEqual(locs, sorted(locs))
        self.assertEqual(c, orig)


if __name__ == "__main__":
    unittest.main()

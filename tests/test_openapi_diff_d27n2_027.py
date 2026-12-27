import copy
import unittest

from repo_ready.openapi_diff_d27n2_027 import compare_openapi


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "string", "enum": ["a", "b"]}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/User"}
                                }
                            }
                        },
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "address": {
                                            "type": "object",
                                            "properties": {"zip": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {}},
                },
            },
            "/old": {"get": {"responses": {"200": {}}}},
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "email": {"type": "string"}},
                }
            }
        },
    }


def kinds(diff):
    return [(c.kind, c.path, c.method, c.location) for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        d = compare_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removed_endpoint_method_and_status(self):
        c = spec()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        d = compare_openapi(spec(), c)
        found = {k[0] for k in kinds(d)}
        self.assertEqual(found, {"path_removed", "method_removed", "response_removed"})
        self.assertTrue(d.has_breaking_changes)

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        d = compare_openapi(spec(), c)
        self.assertEqual([x.kind for x in d.changes], ["required_parameter_added"])
        self.assertTrue(d.has_breaking_changes)

    def test_optional_param_and_field_additive(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        sch = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        sch["properties"]["nick"] = {"type": "string"}
        d = compare_openapi(spec(), c)
        self.assertEqual({x.kind for x in d.changes}, {"optional_parameter_added", "optional_field_added"})
        self.assertFalse(d.has_breaking_changes)

    def test_new_required_request_field_and_became_required(self):
        c = spec()
        sch = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        sch["properties"]["nick"] = {"type": "string"}
        sch["required"] = ["name", "nick", "address"]
        d = compare_openapi(spec(), c)
        self.assertEqual(
            sorted(x.kind for x in d.changes),
            ["field_became_required", "required_request_field_added"],
        )
        self.assertTrue(d.has_breaking_changes)

    def test_nested_schema_diff(self):
        c = spec()
        sch = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        sch["properties"]["address"]["properties"]["zip"]["type"] = "integer"
        sch["properties"]["address"]["properties"]["city"] = {"type": "string"}
        d = compare_openapi(spec(), c)
        self.assertEqual(
            [(x.kind, x.location.split("/schema/")[1]) for x in d.changes],
            [
                ("optional_field_added", "properties/address/properties/city"),
                ("type_changed", "properties/address/properties/zip"),
            ],
        )

    def test_narrowed_enum_breaking_widened_not(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        self.assertEqual([x.kind for x in compare_openapi(spec(), c).changes], ["enum_narrowed"])
        c["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a", "b", "c"]
        d = compare_openapi(spec(), c)
        self.assertEqual([x.kind for x in d.changes], ["enum_widened"])
        self.assertFalse(d.has_breaking_changes)

    def test_removed_response_property_via_ref(self):
        c = spec()
        del c["components"]["schemas"]["User"]["properties"]["email"]
        d = compare_openapi(spec(), c)
        self.assertEqual([x.kind for x in d.changes], ["response_property_removed"])
        self.assertTrue(d.has_breaking_changes)

    def test_added_response_property_non_breaking(self):
        c = spec()
        c["components"]["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        d = compare_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)

    def test_deterministic_and_sorted(self):
        c = spec()
        del c["paths"]["/old"]
        c["paths"]["/a"] = {"get": {}}
        d1 = compare_openapi(spec(), c)
        d2 = compare_openapi(copy.deepcopy(spec()), copy.deepcopy(c))
        self.assertEqual(d1, d2)
        self.assertEqual([x.path for x in d1.changes], ["/a", "/old"])

    def test_recursive_ref_terminates(self):
        s = {"paths": {"/n": {"get": {"responses": {"200": {"content": {"a/b": {"schema": {"$ref": "#/components/schemas/N"}}}}}}}},
             "components": {"schemas": {"N": {"properties": {"next": {"$ref": "#/components/schemas/N"}}}}}}
        self.assertEqual(compare_openapi(s, s).changes, ())

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, {"paths": []})


if __name__ == "__main__":
    unittest.main()

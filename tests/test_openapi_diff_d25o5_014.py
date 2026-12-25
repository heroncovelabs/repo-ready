import copy
import unittest

from repo_ready.openapi_diff_d25o5_014 import diff_openapi


def _doc():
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
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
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
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {"name": {"type": "string"}, "address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "ok"}},
                },
            },
            "/old": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
    }


def _kinds(base, cand):
    r = diff_openapi(base, cand)
    return [(c.kind, c.location, c.breaking) for c in r.changes], r


class TestDiff(unittest.TestCase):
    def test_identical(self):
        _, r = _kinds(_doc(), _doc())
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals(self):
        c = _doc()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        k, r = _kinds(_doc(), c)
        kinds = {x[0] for x in k}
        self.assertEqual(kinds, {"path_removed", "operation_removed", "response_status_removed"})
        self.assertTrue(r.has_breaking_changes)

    def test_new_required_param(self):
        c = _doc()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        k, r = _kinds(_doc(), c)
        self.assertIn(("required_parameter_added", "query:q", True), k)
        self.assertTrue(r.has_breaking_changes)

    def test_optional_param_non_breaking(self):
        c = _doc()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        k, r = _kinds(_doc(), c)
        self.assertEqual(k, [("optional_parameter_added", "query:q", False)])
        self.assertFalse(r.has_breaking_changes)

    def test_additive_optional_fields(self):
        c = _doc()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["nick"] = {"type": "string"}
        c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["extra"] = {}
        c["paths"]["/users"]["get"]["responses"]["500"] = {"description": "x"}
        k, r = _kinds(_doc(), c)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(k), 3)

    def test_new_required_request_field_nested(self):
        c = _doc()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["address"]["required"] = ["zip"]
        s["properties"]["address"]["properties"]["city"] = {"type": "string"}
        s["required"] = ["name", "address"]
        k, r = _kinds(_doc(), c)
        self.assertIn(("request_field_became_required", "request application/json:$.address", True), k)
        self.assertTrue(r.has_breaking_changes)
        s["properties"]["address"]["required"] = ["city"]
        k, _ = _kinds(_doc(), c)
        self.assertIn(("request_field_required_added", "request application/json:$.address.city", True), k)

    def test_nested_response_property_removed(self):
        c = _doc()
        del c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["owner"]["properties"]["name"]
        k, r = _kinds(_doc(), c)
        self.assertEqual(k, [("response_property_removed", "response 200 application/json:$.owner.name", True)])

    def test_enum_narrowed_and_widened(self):
        c = _doc()
        c["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        k, r = _kinds(_doc(), c)
        self.assertEqual(k, [("enum_narrowed", "query:limit", True)])
        c["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a", "b", "c"]
        _, r = _kinds(_doc(), c)
        self.assertFalse(r.has_breaking_changes)

    def test_ref_resolution_and_sorting(self):
        b = _doc()
        c = copy.deepcopy(b)
        b["components"] = {"schemas": {"U": {"type": "object", "properties": {"id": {}, "x": {}}}}}
        c["components"] = {"schemas": {"U": {"type": "object", "properties": {"id": {}}}}}
        for d in (b, c):
            d["paths"]["/a"] = {"get": {"responses": {"200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/U"}}}}}}}
        del c["paths"]["/old"]
        k, r = _kinds(b, c)
        self.assertEqual([x[0] for x in k], ["response_property_removed", "path_removed"])
        self.assertEqual(r.changes, diff_openapi(b, c).changes)


if __name__ == "__main__":
    unittest.main()

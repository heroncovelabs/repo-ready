import copy
import unittest

from repo_ready.openapi_diff_m23_c08 import compare_openapi


def _schema_doc(req_schema=None, resp_schema=None, params=None, extra_path=True):
    op = {
        "parameters": params or [],
        "requestBody": {"content": {"application/json": {"schema": req_schema or {"type": "object"}}}},
        "responses": {
            "200": {"content": {"application/json": {"schema": resp_schema or {"type": "object"}}}},
            "404": {"description": "nf"},
        },
    }
    paths = {"/users": {"post": op, "get": {"responses": {"200": {"description": "ok"}}}}}
    if extra_path:
        paths["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
    return {"openapi": "3.0.0", "paths": paths}


def _kinds(diff):
    return [c.kind for c in diff.changes]


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        d = _schema_doc()
        r = compare_openapi(d, copy.deepcopy(d))
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals_are_breaking(self):
        base = _schema_doc()
        cand = copy.deepcopy(base)
        del cand["paths"]["/health"]
        del cand["paths"]["/users"]["get"]
        del cand["paths"]["/users"]["post"]["responses"]["404"]
        r = compare_openapi(base, cand)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(_kinds(r), ["path_removed", "method_removed", "response_removed"])
        self.assertTrue(all(c.breaking for c in r.changes))

    def test_new_required_param(self):
        base = _schema_doc()
        cand = _schema_doc(params=[{"name": "q", "in": "query", "required": True}])
        r = compare_openapi(base, cand)
        self.assertEqual(_kinds(r), ["required_parameter_added"])
        self.assertTrue(r.has_breaking_changes)

    def test_optional_param_and_became_required(self):
        opt = _schema_doc(params=[{"name": "q", "in": "query"}])
        r = compare_openapi(_schema_doc(), opt)
        self.assertEqual(_kinds(r), ["optional_parameter_added"])
        self.assertFalse(r.has_breaking_changes)
        req = _schema_doc(params=[{"name": "q", "in": "query", "required": True}])
        self.assertTrue(compare_openapi(opt, req).has_breaking_changes)

    def test_additive_optional_field_non_breaking(self):
        base = _schema_doc(req_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _schema_doc(
            req_schema={"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        )
        r = compare_openapi(base, cand)
        self.assertEqual(_kinds(r), ["request_field_added"])
        self.assertFalse(r.has_breaking_changes)

    def test_new_required_field_and_became_required(self):
        base = _schema_doc(req_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _schema_doc(
            req_schema={"type": "object", "required": ["a", "b"],
                        "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        )
        r = compare_openapi(base, cand)
        self.assertEqual(_kinds(r), ["request_field_required", "request_field_required"])
        self.assertTrue(r.has_breaking_changes)

    def test_enum_narrowed(self):
        base = _schema_doc(req_schema={"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        cand = _schema_doc(req_schema={"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        r = compare_openapi(base, cand)
        self.assertEqual(_kinds(r), ["enum_narrowed"])
        self.assertTrue(r.has_breaking_changes)
        self.assertFalse(compare_openapi(cand, base).has_breaking_changes)

    def test_nested_and_ref_schema_diffs(self):
        def doc(inner_props, inner_req):
            return {
                "paths": {"/o": {"put": {
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object", "properties": {"items": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}}}}}},
                    "responses": {"200": {"content": {"application/json": {"schema": {
                        "type": "object", "properties": {"user": {"$ref": "#/components/schemas/U"}}}}}}},
                }}},
                "components": {"schemas": {
                    "I": {"type": "object", "required": inner_req, "properties": inner_props},
                    "U": {"type": "object", "properties": {"name": {"type": "string"}, "id": {"type": "integer"}}
                          if inner_req == [] else {"id": {"type": "integer"}}},
                }},
            }
        base = doc({"x": {"type": "string"}}, [])
        cand = doc({"x": {"type": "string"}, "y": {"type": "string"}}, ["y"])
        r = compare_openapi(base, cand)
        kinds = _kinds(r)
        self.assertIn("request_field_required", kinds)
        self.assertIn("response_property_removed", kinds)
        locs = {c.kind: c.location for c in r.changes}
        self.assertEqual(locs["request_field_required"], "requestBody[application/json].items[].y")
        self.assertEqual(locs["response_property_removed"], "response 200[application/json].user.name")

    def test_additive_response_property_and_status(self):
        base = _schema_doc(resp_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _schema_doc(resp_schema={"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})
        cand["paths"]["/users"]["post"]["responses"]["201"] = {"description": "c"}
        r = compare_openapi(base, cand)
        self.assertEqual(sorted(_kinds(r)), ["response_added", "response_property_added"])
        self.assertFalse(r.has_breaking_changes)

    def test_deterministic_order(self):
        base = _schema_doc()
        cand = copy.deepcopy(base)
        del cand["paths"]["/health"]
        del cand["paths"]["/users"]["get"]
        cand["paths"]["/a"] = {"get": {}}
        r1 = compare_openapi(base, cand)
        r2 = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(r1, r2)
        self.assertEqual([c.path for c in r1.changes], ["/a", "/health", "/users"])

    def test_malformed_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/a": 1}}, {"paths": {}})
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/a": {"get": {"parameters": [{"$ref": "http://x/y"}]}}}},
                            {"paths": {"/a": {"get": {}}}})


if __name__ == "__main__":
    unittest.main()

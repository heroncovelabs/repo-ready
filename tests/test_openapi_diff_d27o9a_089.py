import unittest

from repo_ready.openapi_diff_d27o9a_089 import compare_openapi


def schema_doc(req=None, resp=None, params=None, extra_paths=None):
    op = {"responses": {"200": {"description": "ok"}}}
    if req is not None:
        op["requestBody"] = {"content": {"application/json": {"schema": req}}}
    if resp is not None:
        op["responses"]["200"]["content"] = {"application/json": {"schema": resp}}
    if params:
        op["parameters"] = params
    paths = {"/a": {"post": op}}
    paths.update(extra_paths or {})
    return {"openapi": "3.0.0", "paths": paths}


def kinds(diff):
    return [(c.kind, c.severity) for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        d = schema_doc(req={"type": "object"})
        r = compare_openapi(d, d)
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removed_endpoint_and_method(self):
        base = schema_doc(extra_paths={"/b": {"get": {}}})
        cand = {"paths": {"/a": {"get": {}}}}
        r = compare_openapi(base, cand)
        ks = {c.kind for c in r.changes}
        self.assertIn("path_removed", ks)
        self.assertIn("operation_removed", ks)
        self.assertTrue(r.has_breaking_changes)

    def test_removed_response_status(self):
        base = schema_doc()
        cand = schema_doc()
        cand["paths"]["/a"]["post"]["responses"] = {"201": {}}
        r = compare_openapi(base, cand)
        self.assertEqual(
            kinds(r), [("response_added", "non-breaking"), ("response_removed", "breaking")]
        )

    def test_new_required_param(self):
        p = {"name": "q", "in": "query", "required": True}
        r = compare_openapi(schema_doc(), schema_doc(params=[p]))
        self.assertEqual(kinds(r), [("required_parameter_added", "breaking")])
        self.assertTrue(r.has_breaking_changes)

    def test_optional_param_to_required_and_optional_add(self):
        opt = {"name": "q", "in": "query"}
        req = {"name": "q", "in": "query", "required": True}
        r = compare_openapi(schema_doc(params=[opt]), schema_doc(params=[req]))
        self.assertEqual(kinds(r), [("parameter_became_required", "breaking")])
        r = compare_openapi(schema_doc(), schema_doc(params=[opt]))
        self.assertFalse(r.has_breaking_changes)

    def test_additive_optional_field(self):
        b = {"type": "object", "properties": {"a": {"type": "string"}}}
        c = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        r = compare_openapi(schema_doc(req=b, resp=b), schema_doc(req=c, resp=c))
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(r.changes), 2)

    def test_new_required_field(self):
        b = {"type": "object", "properties": {"a": {"type": "string"}}}
        c = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b", "a"],
        }
        r = compare_openapi(schema_doc(req=b), schema_doc(req=c))
        self.assertTrue(r.has_breaking_changes)
        self.assertIn("request_required_property_added", [c.kind for c in r.changes])
        self.assertIn("request_property_became_required", [c.kind for c in r.changes])

    def test_removed_response_property(self):
        b = {"type": "object", "properties": {"a": {}, "b": {}}}
        c = {"type": "object", "properties": {"a": {}}}
        r = compare_openapi(schema_doc(resp=b), schema_doc(resp=c))
        self.assertEqual(kinds(r), [("response_property_removed", "breaking")])

    def test_enum_narrowed_vs_widened(self):
        b = {"type": "string", "enum": ["a", "b"]}
        c = {"type": "string", "enum": ["a"]}
        self.assertEqual(
            kinds(compare_openapi(schema_doc(req=b), schema_doc(req=c))),
            [("enum_narrowed", "breaking")],
        )
        r = compare_openapi(schema_doc(req=c), schema_doc(req=b))
        self.assertFalse(r.has_breaking_changes)

    def test_nested_and_ref_and_items(self):
        def doc(inner, ref=False):
            d = schema_doc(
                resp={
                    "type": "object",
                    "properties": {"list": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}},
                }
            )
            d["components"] = {"schemas": {"I": inner}}
            return d

        b = doc({"type": "object", "properties": {"x": {"properties": {"y": {}, "z": {}}}}})
        c = doc({"type": "object", "properties": {"x": {"properties": {"y": {}}}}})
        r = compare_openapi(b, c)
        self.assertEqual(len(r.changes), 1)
        self.assertEqual(r.changes[0].kind, "response_property_removed")
        self.assertIn("z", r.changes[0].location)
        self.assertTrue(r.has_breaking_changes)

    def test_recursive_ref_terminates(self):
        d = schema_doc(resp={"$ref": "#/components/schemas/N"})
        d["components"] = {
            "schemas": {"N": {"type": "object", "properties": {"n": {"$ref": "#/components/schemas/N"}}}}
        }
        self.assertEqual(compare_openapi(d, d).changes, ())

    def test_deterministic_sorted(self):
        base = {"paths": {"/z": {"get": {}}, "/b": {"get": {}}, "/a": {"get": {}}}}
        r1 = compare_openapi(base, {"paths": {}})
        r2 = compare_openapi(base, {"paths": {}})
        self.assertEqual(r1, r2)
        self.assertEqual([c.path for c in r1.changes], ["/a", "/b", "/z"])


if __name__ == "__main__":
    unittest.main()

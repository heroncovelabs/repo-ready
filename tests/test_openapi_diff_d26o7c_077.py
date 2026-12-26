import copy
import unittest

from repo_ready.openapi_diff_d26o7c_077 import compare_openapi

JSON = "application/json"


def _op(req=None, res=None, params=None):
    op = {"responses": {"200": {"description": "ok"}}}
    if req is not None:
        op["requestBody"] = {"required": True, "content": {JSON: {"schema": req}}}
    if res is not None:
        op["responses"]["200"]["content"] = {JSON: {"schema": res}}
    if params is not None:
        op["parameters"] = params
    return op


def _spec(paths):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


BASE = _spec(
    {
        "/users": {
            "get": _op(
                res={
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
                    },
                },
                params=[{"name": "limit", "in": "query"}],
            ),
            "post": _op(
                req={
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "role": {"type": "string", "enum": ["a", "b", "c"]},
                    },
                }
            ),
        },
        "/old": {"get": _op()},
    }
)


def kinds(result):
    return [(c.severity, c.kind, c.location) for c in result.changes]


def post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        r = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(r.changes, ())
        self.assertIs(r.has_breaking_changes, False)

    def test_removed_endpoint_and_method(self):
        c = copy.deepcopy(BASE)
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        r = compare_openapi(BASE, c)
        self.assertIs(r.has_breaking_changes, True)
        self.assertIn(("breaking", "path_removed", "/old"), kinds(r))
        self.assertIn(("breaking", "operation_removed", "POST /users"), kinds(r))

    def test_removed_response_code(self):
        c = copy.deepcopy(BASE)
        del c["paths"]["/old"]["get"]["responses"]["200"]
        r = compare_openapi(BASE, c)
        self.assertIn(("breaking", "response_removed", "GET /old response 200"), kinds(r))

    def test_new_required_param(self):
        c = copy.deepcopy(BASE)
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        r = compare_openapi(BASE, c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(r.changes[0].kind, "required_parameter_added")

    def test_additive_optional_is_non_breaking(self):
        c = copy.deepcopy(BASE)
        c["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        post_schema(c)["properties"]["nick"] = {"type": "string"}
        c["paths"]["/new"] = {"get": _op()}
        r = compare_openapi(BASE, c)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(r.non_breaking), 3)

    def test_new_required_request_field(self):
        c = copy.deepcopy(BASE)
        s = post_schema(c)
        s["properties"]["email"] = {"type": "string"}
        s["required"].append("email")
        r = compare_openapi(BASE, c)
        self.assertIn(
            ("breaking", "request_field_required_added", "POST /users request application/json.email"),
            kinds(r),
        )

    def test_narrowed_enum(self):
        c = copy.deepcopy(BASE)
        post_schema(c)["properties"]["role"]["enum"] = ["a", "b"]
        r = compare_openapi(BASE, c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(r.changes[0].kind, "enum_narrowed")

    def test_nested_response_property_removed(self):
        c = copy.deepcopy(BASE)
        schema = c["paths"]["/users"]["get"]["responses"]["200"]["content"][JSON]["schema"]
        del schema["properties"]["address"]["properties"]["zip"]
        r = compare_openapi(BASE, c)
        self.assertEqual(
            kinds(r),
            [("breaking", "response_property_removed", "GET /users response 200 application/json.address.zip")],
        )

    def test_ref_resolution(self):
        b = _spec({"/a": {"post": _op(req={"$ref": "#/components/schemas/X"})}})
        b["components"] = {"schemas": {"X": {"type": "object", "properties": {"a": {"type": "string"}}}}}
        c = copy.deepcopy(b)
        c["components"]["schemas"]["X"]["required"] = ["a"]
        r = compare_openapi(b, c)
        self.assertEqual(r.changes[0].kind, "request_field_became_required")

    def test_deterministic_sorted(self):
        c = copy.deepcopy(BASE)
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        c["paths"]["/zzz"] = {}
        c["paths"]["/aaa"] = {}
        r1, r2 = compare_openapi(BASE, c), compare_openapi(BASE, c)
        self.assertEqual(r1, r2)
        locs = [x.location for x in r1.changes]
        self.assertEqual(locs, sorted(locs))
        self.assertIsInstance(r1.as_dict()["has_breaking_changes"], bool)

    def test_bad_input(self):
        with self.assertRaises(TypeError):
            compare_openapi([], {})


if __name__ == "__main__":
    unittest.main()

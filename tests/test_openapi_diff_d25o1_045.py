import copy
import unittest

from repo_ready.openapi_diff_d25o1_045 import BREAKING_KINDS, OpenApiDiff, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
        "address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        },
    },
}

BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={"schemas": {"User": USER}},
)


def _kinds(diff):
    return [(c.kind, c.method, c.location) for c in diff.changes]


class TestCompareOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.users = self.candidate["paths"]["/users"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self) -> None:
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(diff, OpenApiDiff(()))
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.candidate["paths"]["/health"]
        del self.users["post"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("path_removed", None, ""), ("operation_removed", "post", "")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_operation_are_not_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {}}
        self.users["delete"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("path_added", None, ""), ("operation_added", "delete", "")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.users["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("required_parameter_added", "get", "parameters[header:X-Tenant]"),
                ("required_parameter_added", "get", "parameters[query:limit]"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        self.users["parameters"] = [{"name": "org", "in": "path"}]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("required_parameter_added", "get", "parameters[path:org]"),
                ("required_parameter_added", "post", "parameters[path:org]"),
            ],
        )

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        self.users["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("optional_parameter_added", "get", "parameters[query:offset]")])
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.user["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertIn(
            ("optional_request_field_added", "post", "requestBody[application/json].nickname"),
            _kinds(diff),
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.user["properties"]["email"] = {"type": "string"}
        self.user["required"] = ["name", "email", "role"]
        diff = compare_openapi(BASE, self.candidate)
        breaking = [(c.kind, c.location) for c in diff.breaking_changes]
        self.assertEqual(
            breaking,
            [
                ("required_request_field_added", "requestBody[application/json].email"),
                ("required_request_field_added", "requestBody[application/json].role"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        self.user["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking, c.location) for c in diff.changes],
            [
                ("enum_value_added", False, "requestBody[application/json].role"),
                ("enum_value_removed", True, "requestBody[application/json].role"),
            ],
        )
        self.assertIn("'guest'", diff.changes[1].message)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": ["a", "b"]}
        self.users["get"]["parameters"][0]["schema"] = {"enum": ["a"]}
        diff = compare_openapi(base, self.candidate)
        self.assertEqual(_kinds(diff), [("enum_value_removed", "get", "parameters[query:limit]")])

    def test_nested_schema_diffs(self) -> None:
        address = self.user["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_property_added", "get", "responses[200][application/json][].address.country"),
                ("response_property_removed", "get", "responses[200][application/json][].address.zip"),
                ("required_request_field_added", "post", "requestBody[application/json].address.country"),
                ("response_property_added", "post", "responses[201][application/json].address.country"),
                ("response_property_removed", "post", "responses[201][application/json].address.zip"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        post_responses = self.users["post"]["responses"]
        del post_responses["400"]
        post_responses["409"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking, c.location) for c in diff.changes],
            [
                ("response_status_removed", True, "responses[400]"),
                ("response_status_added", False, "responses[409]"),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(diff), [("response_property_added", "get", "responses[200][application/json].label")]
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/health"]
        self.user["required"] = ["name", "role"]
        self.users["get"]["parameters"][0]["required"] = True
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/health", "/users", "/users"])
        self.assertEqual(first.changes[0].to_dict()["kind"], "path_removed")
        self.assertTrue(all(c.breaking == (c.kind in BREAKING_KINDS) for c in first.changes))

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)
        broken = copy.deepcopy(BASE)
        broken["paths"]["/users"]["post"]["requestBody"] = {"$ref": "#/components/missing"}
        with self.assertRaises(ValueError):
            compare_openapi(BASE, broken)


if __name__ == "__main__":
    unittest.main()

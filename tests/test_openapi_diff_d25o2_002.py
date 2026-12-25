import copy
import unittest

from repo_ready.openapi_diff_d25o2_002 import (
    BREAKING,
    NON_BREAKING,
    OpenApiDiff,
    diff_openapi,
)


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
                "responses": {"200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})},
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
    },
    components={"schemas": {"User": USER}},
)


def _summary(diff):
    return [(c.kind, c.severity, c.path, c.method, c.location) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff, OpenApiDiff(()))
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, [])


class TestEndpoints(unittest.TestCase):
    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("endpoint_removed", BREAKING, "/users", "post", ""),
                ("endpoint_removed", BREAKING, "/users/{id}", "get", ""),
                ("endpoint_removed", BREAKING, "/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_endpoint_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(diff), [("endpoint_added", NON_BREAKING, "/health", "get", "")])
        self.assertFalse(diff.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("parameter_required_added", BREAKING, "/users", "get", "parameter.header.tenant")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("parameter_required_added", BREAKING, "/users", "get", "parameter.query.limit")],
        )
        self.assertIn("became required", diff.changes[0].message)

    def test_optional_parameter_added_and_removed_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = [{"name": "offset", "in": "query"}]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("parameter_removed", NON_BREAKING, "/users", "get", "parameter.query.limit"),
                ("parameter_added", NON_BREAKING, "/users", "get", "parameter.query.offset"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_is_inherited(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "required": True}
        ]
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertIn(
            ("request_field_added", NON_BREAKING, "/users", "post", "requestBody.application/json.nickname"),
            _summary(diff),
        )
        self.assertIn(
            ("response_field_added", NON_BREAKING, "/users", "get", "responses.200.application/json[].nickname"),
            _summary(diff),
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        post = candidate["paths"]["/users"]["post"]
        schema = copy.deepcopy(USER)
        schema["required"] = ["name", "role", "email"]
        schema["properties"]["email"] = {"type": "string"}
        post["requestBody"] = _json(schema)
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("request_field_required_added", BREAKING, "/users", "post", "requestBody.application/json.email"),
                ("request_field_required_added", BREAKING, "/users", "post", "requestBody.application/json.role"),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("request_body_required", BREAKING, "/users", "post", "requestBody")],
        )

    def test_narrowed_request_enum_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            {"type": "object", "properties": {**USER["properties"], "role": {"type": "string", "enum": ["admin", "member"]}}, "required": ["name"]}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("enum_narrowed", BREAKING, "/users", "post", "requestBody.application/json.role")],
        )
        self.assertIn("'guest'", diff.changes[0].message)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"enum": ["x", "y"]}}]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"] = ["x"]
        diff = diff_openapi(base, candidate)
        self.assertEqual(_summary(diff), [("enum_narrowed", BREAKING, "/a", "get", "parameter.query.s")])

    def test_nested_schema_diff(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["User"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["geo"] = {"type": "object", "properties": {"lat": {"type": "number"}}}
        address["required"] = ["city"]
        diff = diff_openapi(BASE, candidate)
        post = [c for c in _summary(diff) if c[3] == "post"]
        self.assertEqual(
            post,
            [
                ("request_field_required_added", BREAKING, "/users", "post", "requestBody.application/json.address.city"),
                ("request_field_added", NON_BREAKING, "/users", "post", "requestBody.application/json.address.geo"),
                ("request_field_removed", BREAKING, "/users", "post", "requestBody.application/json.address.zip"),
                ("response_field_added", NON_BREAKING, "/users", "post", "responses.201.application/json.address.geo"),
                ("response_field_removed", BREAKING, "/users", "post", "responses.201.application/json.address.zip"),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/t": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}}, components={"schemas": {"Node": node}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(diff),
            [("response_field_added", NON_BREAKING, "/t", "get", "responses.200.application/json.label")],
        )


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"name": {"type": "string"}}}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("response_field_removed", BREAKING, "/users/{id}", "get", "responses.200.application/json.address"),
                ("response_field_removed", BREAKING, "/users/{id}", "get", "responses.200.application/json.role"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_status_codes(self) -> None:
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("response_status_removed", BREAKING, "/users", "post", "responses.400"),
                ("response_status_added", NON_BREAKING, "/users", "post", "responses.409"),
            ],
        )

    def test_response_enum_direction(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {**USER, "properties": {**USER["properties"], "role": {"enum": ["admin", "owner"]}}}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in diff.changes],
            [("enum_narrowed", NON_BREAKING), ("enum_widened", BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_order_independent_of_key_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        reordered_base = dict(reversed(list(copy.deepcopy(BASE).items())))
        reordered_base["paths"] = dict(reversed(list(reordered_base["paths"].items())))
        first = diff_openapi(BASE, candidate)
        self.assertEqual(first, diff_openapi(reordered_base, candidate))
        self.assertEqual(first.breaking, first.changes)


if __name__ == "__main__":
    unittest.main()

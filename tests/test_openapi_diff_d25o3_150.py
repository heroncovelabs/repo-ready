import copy
import unittest

from repo_ready.openapi_diff_d25o3_150 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, **extra):
    return {"content": {"application/json": {"schema": schema}}, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_body(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json_body(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"nickname": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.kind, change.severity, change.location) for change in result.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            result.changes,
            (ApiChange("path_removed", BREAKING, "/health", None, "", "path /health was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("operation_removed", BREAKING, "")])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_response_status_code(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("response_removed", BREAKING, "responses.400")])

    def test_removed_response_property_via_ref(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("field_removed", BREAKING, "responses.200.application/json[].email")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["properties"]["address"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("field_removed", NON_BREAKING, "request.body.application/json.address")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("required_parameter_added", BREAKING, "parameters.header.tenant")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("parameter_became_required", BREAKING, "parameters.query.limit")]
        )

    def test_new_optional_parameter_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("optional_parameter_added", NON_BREAKING, "parameters.query.q")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [{"name": "v", "in": "path"}]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("required_parameter_added", BREAKING, "parameters.path.v")]
        )


class TestRequestSchema(unittest.TestCase):
    def _post_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]

    def test_additive_optional_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_field_added", NON_BREAKING, "request.body.application/json.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age", "role"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_field_added", BREAKING, "request.body.application/json.age"),
                ("field_became_required", BREAKING, "request.body.application/json.role"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", BREAKING, "request.body.application/json.role")],
        )
        self.assertIn('"guest"', result.changes[0].message)

    def test_widened_request_enum_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"].append("owner")
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("enum_widened", NON_BREAKING, "request.body.application/json.role")],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("request_body_became_required", BREAKING, "request.body")]
        )

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["name"] = {"type": "integer"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("type_changed", BREAKING, "request.body.application/json.name")]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field(self):
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("required_field_added", BREAKING, "request.body.application/json.address.zip")],
        )

    def test_nested_response_property_removed_inside_array_items(self):
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        profile["properties"]["avatar"] = {"type": "string"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("optional_field_added", NON_BREAKING, "responses.200.application/json[].profile.avatar"),
                ("field_removed", BREAKING, "responses.200.application/json[].profile.nickname"),
            ],
        )

    def test_response_field_becoming_optional_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["required"] = []
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("field_became_optional", BREAKING, "responses.200.application/json[].id")],
        )

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        result = compare_openapi(base, candidate)
        self.assertEqual(result.changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.path, c.method) for c in result.changes],
            [
                ("response_added", "/health", "get"),
                ("operation_added", "/health", "head"),
                ("path_added", "/teams", None),
            ],
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking, ())
        self.assertEqual(len(result.non_breaking), 3)

    def test_changes_are_sorted_and_deterministic(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del candidate["paths"]["/users"]["post"]["responses"]["201"]
        first = compare_openapi(BASE, candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        second = compare_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/health", None, "path_removed"),
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "response_removed"),
                ("/users/{id}", None, "path_removed"),
            ],
        )
        self.assertEqual(first.changes[0].to_dict()["severity"], BREAKING)


if __name__ == "__main__":
    unittest.main()

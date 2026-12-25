import copy
import unittest

from repo_ready.openapi_diff_d25o3_102 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    OpenApiDiff,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
    "type": "object",
    "required": ["id"],
    "properties": {
        "id": {"type": "string"},
        "status": {"type": "string", "enum": ["active", "disabled", "pending"]},
        "address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        },
        "tags": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}}}},
    },
}

NEW_USER = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
        "profile": {"type": "object", "properties": {"bio": {"type": "string"}}},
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
                "requestBody": {"required": True, **_json({"$ref": "#/components/schemas/NewUser"})},
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={"schemas": {"User": USER, "NewUser": NEW_USER}},
)


def _candidate():
    return copy.deepcopy(BASE)


def _records(diff):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = compare_openapi(BASE, _candidate())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [(BREAKING, "path_removed", "/health", None, "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "response_status_removed", "/users", "post", "response 400")],
        )

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["status"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (BREAKING, "response_property_removed", "/users", "get",
                 "response 200 application/json [].status"),
                (BREAKING, "response_property_removed", "/users", "post",
                 "response 201 application/json status"),
                (BREAKING, "response_property_removed", "/users/{id}", "get",
                 "response 200 application/json status"),
            ],
        )

    def test_narrowed_request_enum(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin", "member"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [(BREAKING, "enum_narrowed", "/users", "post", "request application/json role")],
        )
        self.assertIn("'guest'", diff.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [(NON_BREAKING, "enum_widened", "/users", "post", "request application/json role")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_type_change(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewUser"]["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "type_changed", "/users", "post", "request application/json name")],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "required_parameter_added", "/users", "get", "parameter header:X-Tenant")],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameter query:limit")],
        )

    def test_new_optional_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter query:offset")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_ref(self) -> None:
        base = _candidate()
        base["components"]["parameters"] = {"Trace": {"name": "trace", "in": "query"}}
        base["paths"]["/health"]["parameters"] = [{"$ref": "#/components/parameters/Trace"}]
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Trace"]["required"] = True
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [(BREAKING, "parameter_became_required", "/health", "get", "parameter query:trace")],
        )


class TestRequestFields(unittest.TestCase):
    def test_additive_optional_field(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [(NON_BREAKING, "optional_request_field_added", "/users", "post",
              "request application/json nickname")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = _candidate()
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "required_request_field_added", "/users", "post",
              "request application/json email")],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "request_field_became_required", "/users", "post",
              "request application/json role")],
        )

    def test_request_body_became_required(self) -> None:
        base = _candidate()
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        self.assertEqual(
            _records(compare_openapi(base, BASE)),
            [(BREAKING, "request_body_became_required", "/users", "post", "request")],
        )

    def test_additive_response_property(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {**USER, "properties": {**USER["properties"], "created": {"type": "string"}}}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [(NON_BREAKING, "response_property_added", "/users/{id}", "get",
              "response 200 application/json created")],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["NewUser"]["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["required"] = ["avatar"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [(BREAKING, "required_request_field_added", "/users", "post",
              "request application/json profile.avatar")],
        )

    def test_nested_response_property_removed_in_array_items(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["tags"]["items"]["properties"]["label"]
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"]["zip"]
        records = _records(compare_openapi(BASE, candidate))
        self.assertIn(
            (BREAKING, "response_property_removed", "/users/{id}", "get",
             "response 200 application/json tags[].label"),
            records,
        )
        self.assertIn(
            (BREAKING, "response_property_removed", "/users", "get",
             "response 200 application/json [].address.zip"),
            records,
        )
        self.assertEqual(len(records), 6)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "string"}
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [(NON_BREAKING, "response_property_added", "/tree", "get",
              "response 200 application/json name")],
        )


class TestOrderingAndVerdict(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/audit"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["patch"] = {"responses": {"200": {}}}
        del candidate["paths"]["/users"]["get"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (NON_BREAKING, "path_added", "/audit", None, ""),
                (BREAKING, "path_removed", "/health", None, ""),
                (BREAKING, "operation_removed", "/users", "get", ""),
                (NON_BREAKING, "response_status_added", "/users", "post", "response 409"),
                (NON_BREAKING, "operation_added", "/users", "patch", ""),
            ],
        )
        self.assertEqual(compare_openapi(BASE, candidate), diff)
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(len(diff.breaking_changes), 2)

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertIsInstance(diff.changes[0], ApiChange)
        self.assertEqual(
            diff.to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "severity": BREAKING,
                        "kind": "path_removed",
                        "path": "/health",
                        "method": None,
                        "location": "",
                        "message": "path /health was removed",
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()

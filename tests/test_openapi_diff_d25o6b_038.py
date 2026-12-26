import copy
import unittest

from repo_ready.openapi_diff_d25o6b_038 import ApiChange, OpenApiDiff, diff_openapi

JSON = "application/json"


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=True):
    return {"required": required, "content": {JSON: {"schema": schema}}}


def _response(schema):
    return {"description": "ok", "content": {JSON: {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _response(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["id"],
                                "properties": {
                                    "id": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            },
                        }
                    )
                },
            },
            "post": {
                "requestBody": _body(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                        },
                    }
                ),
                "responses": {"201": _response({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _response({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "zip": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
)


def _kinds(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self):
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff, OpenApiDiff(()))
        self.assertFalse(diff.has_breaking_changes)

    def test_empty_documents(self):
        self.assertEqual(diff_openapi({}, {}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            diff.changes,
            (ApiChange("/users/{id}", "", "", "path_removed", True, "path removed"),),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "operation_removed", True)],
        )

    def test_removed_response_status(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["delete"]["responses"] = {"200": {"description": "ok"}}
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [
                ("/users/{id}", "delete", "responses[200]", "response_added", False),
                ("/users/{id}", "delete", "responses[204]", "response_removed", True),
            ],
        )

    def test_removed_response_property(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][JSON]["schema"][
            "items"
        ]["properties"]["email"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users",
                    "get",
                    "responses[200].content[application/json][].email",
                    "property_removed",
                    True,
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_request_body(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["requestBody"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody", "request_body_removed", True)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameters[header:tenant]", "required_parameter_added", True)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters[query:limit]", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameters[query:q]", "optional_parameter_added", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_override_is_merged(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "required": True}
        ]
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_parameter_ref_is_resolved(self):
        base = copy.deepcopy(BASE)
        base["components"]["parameters"] = {"Limit": {"name": "limit", "in": "query"}}
        base["paths"]["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Limit"}]
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        self.assertEqual(
            [c.kind for c in diff_openapi(base, candidate).changes],
            ["parameter_became_required"],
        )


class TestRequestSchemas(unittest.TestCase):
    def _post_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]

    def test_additive_optional_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users",
                    "post",
                    "requestBody.content[application/json].nickname",
                    "optional_property_added",
                    False,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["required_property_added"])
        self.assertTrue(diff.has_breaking_changes)

    def test_field_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["required"].append("role")
        self.assertEqual(
            [(c.kind, c.breaking) for c in diff_openapi(BASE, candidate).changes],
            [("property_became_required", True)],
        )

    def test_narrowed_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking, c.detail) for c in diff.changes],
            [
                (
                    "requestBody.content[application/json].role",
                    "enum_narrowed",
                    True,
                    "enum values removed: 'guest'",
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            [(c.kind, c.breaking) for c in diff_openapi(BASE, candidate).changes],
            [("enum_widened", False)],
        )

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(
            [(c.kind, c.breaking) for c in diff_openapi(BASE, candidate).changes],
            [("type_changed", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_ref_property_removed_in_response(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"][
            "zip"
        ]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users",
                    "post",
                    "responses[201].content[application/json].address.zip",
                    "property_removed",
                    True,
                ),
                (
                    "/users/{id}",
                    "get",
                    "responses[200].content[application/json].address.zip",
                    "property_removed",
                    True,
                ),
            ],
        )

    def test_nested_response_property_added_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"][
            "country"
        ] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual({c.kind for c in diff.changes}, {"property_added"})
        self.assertFalse(diff.has_breaking_changes)

    def test_nested_request_required_field_inside_array(self):
        base = _spec(
            {
                "/orders": {
                    "post": {
                        "requestBody": _body(
                            {
                                "type": "object",
                                "properties": {
                                    "lines": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {"sku": {"type": "string"}},
                                        },
                                    }
                                },
                            }
                        )
                    }
                }
            }
        )
        candidate = copy.deepcopy(base)
        items = candidate["paths"]["/orders"]["post"]["requestBody"]["content"][JSON]["schema"][
            "properties"
        ]["lines"]["items"]
        items["properties"]["qty"] = {"type": "integer"}
        items["required"] = ["qty"]
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [
                (
                    "/orders",
                    "post",
                    "requestBody.content[application/json].lines[].qty",
                    "required_property_added",
                    True,
                )
            ],
        )

    def test_recursive_schema_terminates(self):
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _response({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("/tree", "get", "responses[200].content[application/json].label", "property_added", False)],
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/accounts"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        first = diff_openapi(BASE, candidate)
        self.assertEqual(first.changes, tuple(sorted(first.changes)))
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [
                ("/accounts", "path_added"),
                ("/users", "required_parameter_added"),
                ("/users/{id}", "path_removed"),
            ],
        )
        self.assertEqual(diff_openapi(BASE, candidate), first)
        self.assertEqual(first.breaking_changes, first.changes[1:])


if __name__ == "__main__":
    unittest.main()

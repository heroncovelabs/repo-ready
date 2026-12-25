import copy
import unittest

from repo_ready.openapi_diff_d25o3_038 import ApiChange, OpenApiDiff, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
    "type": "object",
    "required": ["id"],
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "status": {"type": "string", "enum": ["active", "disabled", "pending"]},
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
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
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
    components={"schemas": {"User": USER}},
)


def _kinds(diff):
    return [(c.path, c.method, c.location, c.kind) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff, OpenApiDiff(()))
        self.assertIs(diff.has_breaking_changes, False)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/health", "", "", "path_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users/{id}", "delete", "", "operation_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "post", "response 400", "response_status_removed")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_through_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "response 200 application/json: [].name",
                 "response_property_removed"),
                ("/users", "post", "response 201 application/json: name",
                 "response_property_removed"),
                ("/users/{id}", "get", "response 200 application/json: name",
                 "response_property_removed"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameter header:tenant", "required_parameter_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameter query:limit", "parameter_became_required")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter query:q", "optional_parameter_added")]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter query:limit", "enum_narrowed")]
        )


class TestRequestFields(unittest.TestCase):
    def _post_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request application/json: nickname",
              "optional_request_field_added")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_response_property_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            {change.kind for change in diff.changes}, {"response_property_added"}
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request application/json: email",
              "required_request_field_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["required"].append("role")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request application/json: role",
              "request_field_became_required")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_and_widened_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["role"]["enum"] = ["member", "guest"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request application/json: role", "enum_narrowed"),
                ("/users", "post", "request application/json: role", "enum_widened"),
            ],
        )
        self.assertEqual(
            [change.breaking for change in diff.changes], [True, False]
        )
        self.assertTrue(diff.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "request application/json: address.zip",
              "required_request_field_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_response_property_removed_and_type_changed(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["User"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["city"]["type"] = "object"
        diff = diff_openapi(BASE, candidate)
        get_user = [c for c in diff.changes if c.path == "/users/{id}"]
        self.assertEqual(
            [(c.location, c.kind) for c in get_user],
            [
                ("response 200 application/json: address.city", "type_changed"),
                ("response 200 application/json: address.zip", "response_property_removed"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_enum_narrowed_in_array_items(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"] = [
            "active", "disabled",
        ]
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            ("/users", "get", "response 200 application/json: [].status", "enum_narrowed"),
            _kinds(diff),
        )

    def test_self_referencing_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestOrderingAndVerdict(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/admin"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/admin", "", "", "path_added"),
                ("/health", "", "", "path_removed"),
                ("/users", "get", "parameter query:q", "optional_parameter_added"),
                ("/users", "get", "response 404", "response_status_added"),
            ],
        )
        self.assertEqual(diff, diff_openapi(BASE, copy.deepcopy(candidate)))
        self.assertEqual([c.kind for c in diff.breaking_changes], ["path_removed"])
        self.assertIs(diff.has_breaking_changes, True)

    def test_non_breaking_additions_pass_gate(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            diff.changes,
            (
                ApiChange(
                    "/users/{id}", "patch", "", "operation_added",
                    "operation PATCH /users/{id} was added",
                ),
            ),
        )
        self.assertIs(diff.has_breaking_changes, False)


if __name__ == "__main__":
    unittest.main()

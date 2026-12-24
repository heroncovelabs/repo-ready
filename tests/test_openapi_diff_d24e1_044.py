import copy
import unittest

from repo_ready.openapi_diff_d24e1_044 import CHANGE_KINDS, Change, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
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
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(result):
    return [(c.kind, c.path, c.method, c.location, c.field, c.breaking) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("path_removed", "/users/{id}", None, None, None, True)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("operation_removed", "/users/{id}", "delete", None, None, True)],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("response_status_removed", "/users", "post", "responses", "400", True)],
        )

    def test_removed_response_property_via_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("response_property_removed", "/users", "get",
                 "responses 200 application/json", "[].name", True),
                ("response_property_removed", "/users", "post",
                 "responses 201 application/json", "name", True),
                ("response_property_removed", "/users/{id}", "get",
                 "responses 200 application/json", "name", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_param(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("required_parameter_added", "/users", "get", "parameters", "header:tenant", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_param_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("required_parameter_added", "/users", "get", "parameters", "query:limit", True)],
        )

    def test_new_optional_param_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("optional_parameter_added", "/users", "get", "parameters", "query:q", False)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _request(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._request(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("optional_request_field_added", "/users", "post",
              "requestBody application/json", "nickname", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = self._request(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("required_request_field_added", "/users", "post",
              "requestBody application/json", "email", True)],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = _candidate()
        self._request(candidate)["required"].append("role")
        self.assertEqual(
            [c.kind for c in diff_openapi(BASE, candidate).changes],
            ["required_request_field_added"],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _candidate()
        self._request(candidate)["properties"]["role"]["enum"] = ["admin", "user"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("enum_narrowed", "/users", "post", "requestBody application/json", "role", True)],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._request(candidate)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        self._request(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(
            [(c.kind, c.field, c.breaking) for c in diff_openapi(BASE, candidate).changes],
            [("type_changed", "name", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country", "zip"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("required_request_field_added", "/users", "post",
                 "requestBody application/json", "address.country", True),
                ("required_request_field_added", "/users", "post",
                 "requestBody application/json", "address.zip", True),
            ],
        )

    def test_nested_response_property_removed_and_added(self) -> None:
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        by_route = [(c.method, c.path, c.field, c.kind) for c in result.changes]
        self.assertEqual(
            by_route,
            [
                ("get", "/users", "[].profile.avatar", "response_property_removed"),
                ("get", "/users", "[].profile.website", "response_property_added"),
                ("post", "/users", "profile.avatar", "response_property_removed"),
                ("post", "/users", "profile.website", "response_property_added"),
                ("get", "/users/{id}", "profile.avatar", "response_property_removed"),
                ("get", "/users/{id}", "profile.website", "response_property_added"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": ref}},
        }
        spec = {
            "paths": {"/tree": {"get": {"responses": {"200": _json(ref)}}}},
            "components": {"schemas": {"Node": node}},
        }
        candidate = copy.deepcopy(spec)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            [(c.field, c.kind) for c in diff_openapi(spec, candidate).changes],
            [("label", "response_property_added")],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("path_added", "/health", None, None, None, False),
                ("response_status_added", "/users", "post", "responses", "409", False),
                ("operation_added", "/users/{id}", "patch", None, None, False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_deterministic_sorted_output(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"] = [
            {"name": "z", "in": "query", "required": True},
            {"name": "a", "in": "query", "required": True},
        ]
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [
            (c.path, c.method or "", c.location or "", c.field or "", c.kind)
            for c in first.changes
        ]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [(c.field, c.kind) for c in first.changes],
            [
                ("query:a", "required_parameter_added"),
                ("query:limit", "parameter_removed"),
                ("query:z", "required_parameter_added"),
                (None, "path_removed"),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 3)
        self.assertIsInstance(first.changes[0], Change)
        self.assertEqual(first.changes[0].to_dict()["kind"], first.changes[0].kind)

    def test_breaking_flag_matches_kind_table(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        result = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in result.changes], ["parameter_removed"])
        for change in result.changes:
            self.assertEqual(change.breaking, CHANGE_KINDS[change.kind])


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_unresolved_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()

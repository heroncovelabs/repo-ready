import copy
import unittest

from repo_ready.openapi_diff_d25o6a_126 import ApiChange, OpenApiDiff, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "name": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        },
                    },
                },
                "NewUser": {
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
                },
            }
        },
    }


def _kinds(result: OpenApiDiff) -> list[tuple[str, str | None, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes_and_gate_passes(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertIs(result.has_breaking_changes, False)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", None, "", "path_removed", True)])
        self.assertIs(result.has_breaking_changes, True)

    def test_removed_method(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "operation_removed", True)])

    def test_removed_response_status_code(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "response.400", "response_removed", True)]
        )

    def test_removed_response_property(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "response.200.application/json[].name",
                    "response_field_removed", True,
                )
            ],
        )

    def test_removed_media_type(self) -> None:
        candidate = _base()
        content = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        result = diff_openapi(_base(), candidate)
        self.assertIn(
            ("/users", "post", "request.application/json", "media_type_removed", True),
            _kinds(result),
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter.header.tenant", "parameter_required", True)],
        )
        self.assertIs(result.has_breaking_changes, True)

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter.query.limit", "parameter_required", True)],
        )

    def test_newly_required_request_field(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request.application/json.role",
                    "request_field_required", True,
                )
            ],
        )

    def test_request_body_becomes_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "request", "request_body_required", True)]
        )


class TestEnumsAndTypes(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin", "member",
        ]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.role", "enum_narrowed", True)],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.role", "enum_widened", False)],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_type_change_is_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["User"]["properties"]["id"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "response.200.application/json[].id", "type_changed", True)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_changes_are_not_breaking(self) -> None:
        candidate = _base()
        users = candidate["paths"]["/users"]
        users["get"]["parameters"].append({"name": "cursor", "in": "query"})
        users["get"]["responses"]["404"] = {"description": "missing"}
        users["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        schemas = candidate["components"]["schemas"]
        schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        schemas["User"]["properties"]["email"] = {"type": "string"}

        result = diff_openapi(_base(), candidate)

        self.assertEqual(
            _kinds(result),
            [
                ("/health", None, "", "path_added", False),
                ("/users", "get", "parameter.query.cursor", "parameter_added", False),
                (
                    "/users", "get", "response.200.application/json[].email",
                    "response_field_added", False,
                ),
                ("/users", "get", "response.404", "response_added", False),
                ("/users", "patch", "", "operation_added", False),
                (
                    "/users", "post", "request.application/json.nickname",
                    "request_field_added", False,
                ),
            ],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_relaxed_requirements_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["required"] = []
        del candidate["paths"]["/users"]["get"]["parameters"][0]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter.query.limit", "parameter_removed", False)],
        )
        self.assertIs(result.has_breaking_changes, False)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"]["zip"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "response.200.application/json[].address.zip",
                    "response_field_removed", True,
                )
            ],
        )

    def test_nested_request_fields(self) -> None:
        candidate = _base()
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request.application/json.address.country",
                    "request_field_required", True,
                ),
                (
                    "/users", "post", "request.application/json.address.zip",
                    "request_field_added", False,
                ),
            ],
        )
        self.assertEqual(len(result.breaking_changes), 1)

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        user = base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(base, candidate)
        self.assertIn(
            (
                "/users", "get", "response.200.application/json[].name",
                "response_field_removed", True,
            ),
            _kinds(result),
        )


class TestDeterminismAndOutput(unittest.TestCase):
    def test_order_is_independent_of_input_order(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        candidate["paths"]["/z"] = {"get": {"responses": {}}}
        reordered = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/users/{id}", "/z"])

    def test_to_dict(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(_base(), candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(diff_openapi(_base(), candidate).changes[0], ApiChange)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())  # type: ignore[arg-type]

    def test_rejects_unresolved_ref(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()

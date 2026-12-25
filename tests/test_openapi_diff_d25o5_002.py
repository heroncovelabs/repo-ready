import copy
import dataclasses
import unittest

from repo_ready.openapi_diff_d25o5_002 import ChangeRecord, diff_openapi


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "required": False},
                    ],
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
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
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
                            }
                        },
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
                        "id": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {
                                "email": {"type": "string"},
                                "nickname": {"type": "string"},
                            },
                        },
                    },
                }
            }
        },
    }


def kinds(result) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(base_spec(), base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users/{id}", "", "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users/{id}", "delete", "", "operation_removed", True)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "post", "responses.400", "response_status_removed", True)],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "get", "responses.200.application/json[].id",
              "response_property_removed", True)],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["member"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "post", "requestBody.application/json.role", "enum_narrowed", True)],
        )
        self.assertIn("'admin'", result.changes[0].message)

    def test_type_change_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "post", "requestBody.application/json.name", "type_changed", True)],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "post", "requestBody.application/json.email",
              "required_request_field_added", True)],
        )

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["required"].append("role")
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "post", "requestBody.application/json.role",
              "request_field_became_required", True)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_additions_are_not_breaking(self) -> None:
        candidate = base_spec()
        paths = candidate["paths"]
        paths["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        paths["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        paths["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        schema = paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        schema["properties"]["role"]["enum"].append("guest")
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}

        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/health", "", "", "path_added", False),
                ("/users", "get", "parameters.query.cursor", "optional_parameter_added", False),
                ("/users", "get", "responses.200.application/json[].created",
                 "response_property_added", False),
                ("/users", "post", "requestBody.application/json.nickname",
                 "optional_request_field_added", False),
                ("/users", "post", "requestBody.application/json.role", "enum_widened", False),
                ("/users", "post", "responses.409", "response_status_added", False),
                ("/users/{id}", "patch", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_widened_response_enum_is_breaking(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["id"]["enum"] = ["a"]
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["id"]["enum"] = ["a", "b"]
        self.assertEqual(
            kinds(diff_openapi(base, candidate)),
            [("/users", "get", "responses.200.application/json[].id", "enum_widened", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"][
            "properties"]["email"]
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [("/users", "get", "responses.200.application/json[].profile.email",
              "response_property_removed", True)],
        )

    def test_nested_request_field_additions(self) -> None:
        candidate = base_spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["street"]
        self.assertEqual(
            kinds(diff_openapi(base_spec(), candidate)),
            [
                ("/users", "post", "requestBody.application/json.address.street",
                 "required_request_field_added", True),
                ("/users", "post", "requestBody.application/json.address.zip",
                 "optional_request_field_added", False),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        def spec(extra: dict) -> dict:
            node = {"type": "object", "properties": {
                "child": {"$ref": "#/components/schemas/Node"}, **extra}}
            return {
                "paths": {"/tree": {"get": {"responses": {"200": {"content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
                "components": {"schemas": {"Node": node}},
            }

        result = diff_openapi(spec({"label": {"type": "string"}}), spec({}))
        self.assertEqual(
            kinds(result),
            [("/tree", "get", "responses.200.application/json.label",
              "response_property_removed", True)],
        )


class TestDeterminismAndRecords(unittest.TestCase):
    def test_output_is_sorted_and_independent_of_key_order(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        reordered = dict(reversed(list(candidate["paths"].items())))
        candidate_reordered = {**candidate, "paths": reordered}

        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), candidate_reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)

    def test_record_is_frozen_and_serialisable(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        change = diff_openapi(base_spec(), candidate).changes[0]
        self.assertIsInstance(change, ChangeRecord)
        self.assertEqual(change.to_dict()["kind"], "path_removed")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "x"  # type: ignore[misc]

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())  # type: ignore[arg-type]

    def test_rejects_unresolved_ref(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(base_spec(), candidate)


if __name__ == "__main__":
    unittest.main()

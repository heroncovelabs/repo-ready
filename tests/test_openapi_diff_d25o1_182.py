import copy
import unittest

from repo_ready.openapi_diff_d25o1_182 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    DiffReport,
    diff_openapi,
)


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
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
                                            "properties": {
                                                "city": {"type": "string"},
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def kinds(report: DiffReport) -> list[tuple[str, str, str]]:
    return [(change.kind, change.location, change.severity) for change in report.changes]


class TestUnchanged(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(base_spec(), base_spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            report.changes,
            (ChangeRecord("/users/{id}", None, "", "path_removed", BREAKING,
                          "path /users/{id} was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(report), [("method_removed", "", BREAKING)])
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(report), [("response_status_removed", "responses.400", BREAKING)])

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report),
            [("response_property_removed", "responses.200.application/json[].email", BREAKING)],
        )

    def test_removed_media_type_is_breaking(self) -> None:
        candidate = base_spec()
        content = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("media_type_removed", "requestBody.application/json", BREAKING)]
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("required_parameter_added", "parameters.header.tenant", BREAKING)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("parameter_became_required", "parameters.query.limit", BREAKING)]
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("optional_parameter_added", "parameters.query.q", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_apply_to_operations(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "If-Match", "in": "header", "required": True}
        )
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("required_parameter_added", "parameters.header.If-Match", BREAKING)]
        )
        self.assertEqual(report.changes[0].method, "delete")


class TestRequestSchema(unittest.TestCase):
    def schema(self, spec: dict) -> dict:
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = base_spec()
        self.schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report),
            [("optional_field_added", "requestBody.application/json.nickname", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = base_spec()
        schema = self.schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("required_field_added", "requestBody.application/json.age", BREAKING)]
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        self.schema(candidate)["required"].append("role")
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report),
            [("field_became_required", "requestBody.application/json.role", BREAKING)],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("request_body_became_required", "requestBody", BREAKING)]
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = base_spec()
        self.schema(narrowed)["properties"]["role"]["enum"] = ["admin"]
        report = diff_openapi(base_spec(), narrowed)
        self.assertEqual(
            kinds(report), [("enum_narrowed", "requestBody.application/json.role", BREAKING)]
        )

        widened = base_spec()
        self.schema(widened)["properties"]["role"]["enum"].append("guest")
        report = diff_openapi(base_spec(), widened)
        self.assertEqual(
            kinds(report), [("enum_widened", "requestBody.application/json.role", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_is_breaking(self) -> None:
        candidate = base_spec()
        self.schema(candidate)["properties"]["name"] = {"type": "integer"}
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report), [("type_changed", "requestBody.application/json.name", BREAKING)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self) -> None:
        candidate = base_spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report),
            [
                ("optional_field_added", "requestBody.application/json.address.country",
                 NON_BREAKING),
                ("required_field_added", "requestBody.application/json.address.zip", BREAKING),
            ],
        )

    def test_nested_response_property_through_ref_and_array(self) -> None:
        candidate = base_spec()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(report),
            [
                ("response_property_removed",
                 "responses.200.application/json[].profile.avatar", BREAKING),
                ("response_property_added",
                 "responses.200.application/json[].profile.website", NON_BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            kinds(report),
            [("response_property_removed", "responses.200.application/json[].email", BREAKING)],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [
                ("/health", None, "path_added"),
                ("/users", "post", "response_status_added"),
                ("/users/{id}", "get", "method_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_deterministically(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        candidate["paths"]["/a"] = {"get": {}}
        first = diff_openapi(base_spec(), candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(base_spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/a", None, "path_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "response_status_removed"),
                ("/users/{id}", None, "path_removed"),
            ],
        )
        self.assertEqual([c.to_dict()["kind"] for c in first.breaking],
                         ["required_parameter_added", "response_status_removed", "path_removed"])


if __name__ == "__main__":
    unittest.main()

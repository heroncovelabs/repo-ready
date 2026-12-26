import copy
import unittest

from repo_ready.openapi_diff_d26o7c_089 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Shop", "version": "1.0.0"},
    "paths": {
        "/users": {
            "parameters": [{"name": "X-Tenant", "in": "header", "schema": {"type": "string"}}],
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"$ref": "#/components/parameters/Sort"},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                            }
                        },
                    },
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}},
                },
                "responses": {
                    "201": {
                        "description": "created",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/User"}}},
                    },
                    "400": {"description": "bad request"},
                },
            },
        },
        "/users/{id}": {
            "delete": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "responses": {"204": {"description": "deleted"}},
            },
        },
    },
    "components": {
        "parameters": {
            "Sort": {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}},
        },
        "schemas": {
            "Address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            },
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "address": {"$ref": "#/components/schemas/Address"},
                },
            },
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "address": {"$ref": "#/components/schemas/Address"},
                },
            },
        },
    },
}


def _summary(report):
    return [(c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            report.changes,
            (ApiChange("/users/{id}", "", "#/paths/~1users~1{id}", "path_removed", True, "path /users/{id} was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_summary(report), [("post", "#/paths/~1users/post", "operation_removed", True)])

    def test_removed_response_status_code_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report), [("post", "#/paths/~1users/post/responses/400", "response_removed", True)]
        )

    def test_removed_response_property_is_breaking(self) -> None:
        del self.candidate["components"]["schemas"]["User"]["properties"]["name"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "get",
                    "#/paths/~1users/get/responses/200/content/application~1json/schema/items/properties/name",
                    "field_removed",
                    True,
                ),
                (
                    "post",
                    "#/paths/~1users/post/responses/201/content/application~1json/schema/properties/name",
                    "field_removed",
                    True,
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["parameters"]
        report = diff_openapi(BASE, self.candidate)
        # Path-level parameters apply to every operation under the path.
        self.assertEqual(
            _summary(report),
            [
                ("get", "#/paths/~1users/get/parameters/header/X-Tenant", "parameter_removed", True),
                ("post", "#/paths/~1users/post/parameters/header/X-Tenant", "parameter_removed", True),
            ],
        )


class TestRequiredParams(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report), [("get", "#/paths/~1users/get/parameters/query/org", "required_parameter_added", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("get", "#/paths/~1users/get/parameters/query/limit", "parameter_became_required", True)],
        )

    def test_operation_parameter_overrides_path_level_one(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("get", "#/paths/~1users/get/parameters/header/X-Tenant", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("get", "#/paths/~1users/get/parameters/query/offset", "optional_parameter_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_enum_narrowed_through_ref_is_breaking(self) -> None:
        self.candidate["components"]["parameters"]["Sort"]["schema"]["enum"] = ["asc"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [("get", "#/paths/~1users/get/parameters/query/sort/schema", "enum_narrowed", True)],
        )


class TestRequestSchemaFields(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.new_user = self.candidate["components"]["schemas"]["NewUser"]

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.new_user["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "post",
                    "#/paths/~1users/post/requestBody/content/application~1json/schema/properties/nickname",
                    "field_added",
                    False,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self) -> None:
        self.candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual({c.kind for c in report.changes}, {"field_added"})
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        self.new_user["properties"]["email"] = {"type": "string"}
        self.new_user["required"].append("email")
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual([c.kind for c in report.changes], ["required_field_added"])
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        self.new_user["required"].append("role")
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("field_became_required", True)])

    def test_request_field_becoming_optional_is_not_breaking(self) -> None:
        self.new_user["required"] = []
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("field_became_optional", False)])

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        self.new_user["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in report.changes], [("enum_narrowed", True), ("enum_widened", False)]
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_changed_type_is_breaking(self) -> None:
        self.new_user["properties"]["name"] = {"type": "integer"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("type_changed", True)])

    def test_request_body_becoming_optional_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_summary(report), [("post", "#/paths/~1users/post/requestBody", "request_body_became_optional", False)])

    def test_new_required_request_body_is_breaking(self) -> None:
        self.candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [("required_request_body_added", True)])


class TestNestedSchemaDiffs(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.address = self.candidate["components"]["schemas"]["Address"]

    def test_nested_property_removal_is_reported_in_request_and_responses(self) -> None:
        del self.address["properties"]["zip"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            [
                "#/paths/~1users/get/responses/200/content/application~1json/schema/items/properties/address/properties/zip",
                "#/paths/~1users/post/requestBody/content/application~1json/schema/properties/address/properties/zip",
                "#/paths/~1users/post/responses/201/content/application~1json/schema/properties/address/properties/zip",
            ],
        )
        self.assertTrue(all(c.kind == "field_removed" and c.breaking for c in report.changes))

    def test_nested_optional_addition_is_not_breaking(self) -> None:
        self.address["properties"]["country"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual({(c.kind, c.breaking) for c in report.changes}, {("field_added", False)})
        self.assertEqual(len(report.changes), 3)

    def test_nested_required_request_field_is_breaking(self) -> None:
        self.address["required"] = ["city"]
        report = diff_openapi(BASE, self.candidate)
        # ``required`` changes are only tracked in request schemas.
        self.assertEqual(
            _summary(report),
            [
                (
                    "post",
                    "#/paths/~1users/post/requestBody/content/application~1json/schema/properties/address/properties/city",
                    "field_became_required",
                    True,
                )
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual({c.kind for c in report.changes}, {"field_added"})
        self.assertEqual(len(report.changes), 2)


class TestReport(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["responses"][404] = {"description": "missing"}
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        reordered = dict(reversed(list(candidate.items())))
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))

        report = diff_openapi(BASE, candidate)
        self.assertEqual(report, diff_openapi(BASE, reordered))
        keys = [(c.path, c.method, c.location, c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [c.kind for c in report.changes],
            ["path_added", "field_removed", "response_added", "field_removed", "path_removed"],
        )
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.breaking_changes), 3)

    def test_to_dict(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        data = diff_openapi(BASE, candidate).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertEqual(data["changes"][0]["method"], "")

    def test_every_breaking_kind_is_a_known_kind(self) -> None:
        self.assertLessEqual(BREAKING_KINDS, CHANGE_KINDS)

    def test_invalid_documents_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        with self.assertRaises(ValueError):
            diff_openapi(BASE, {"swagger": "2.0", "openapi": "2.0"})


if __name__ == "__main__":
    unittest.main()

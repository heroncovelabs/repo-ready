import copy
import unittest

from repo_ready.openapi_diff_d24e1_395 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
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
                                        "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "tags": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"label": {"type": "string"}}},
                        },
                    },
                }
            }
        },
    }


def _post_body(spec: dict) -> dict:
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(report) -> list[tuple[str, str, str, bool]]:
    return [(c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestDiffOpenapi(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(_base_spec(), _base_spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_operation_and_path_are_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in report.changes],
            [
                ("/pets", "post", "operation_removed", True),
                ("/pets/{id}", "delete", "operation_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_operation_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("get", "", "operation_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking_and_added_is_not(self) -> None:
        candidate = _base_spec()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("post", "responses/400", "response_removed", True),
                ("post", "responses/409", "response_added", False),
            ],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        get = candidate["paths"]["/pets"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("get", "parameters/header/X-Tenant", "parameter_added", True),
                ("get", "parameters/query/limit", "parameter_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_added_and_parameter_removed(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = [{"name": "offset", "in": "query"}]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("get", "parameters/query/limit", "parameter_removed", True),
                ("get", "parameters/query/offset", "parameter_added", False),
            ],
        )

    def test_path_level_parameter_changes_are_detected(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets/{id}"]["parameters"][0]["schema"] = {"type": "integer"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("delete", "parameters/path/id/schema", "type_changed", True)])

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("post", "requestBody/application/json/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _base_spec()
        body = _post_body(candidate)
        body["properties"]["age"] = {"type": "integer"}
        body["required"] = ["name", "age", "status"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("post", "requestBody/application/json/properties/age", "property_added", True),
                ("post", "requestBody/application/json/properties/status", "required_added", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base_spec()
        _post_body(narrowed)["properties"]["status"]["enum"] = ["available", "sold"]
        report = diff_openapi(_base_spec(), narrowed)
        self.assertEqual(
            _kinds(report),
            [("post", "requestBody/application/json/properties/status", "enum_narrowed", True)],
        )
        self.assertIn('"pending"', report.changes[0].message)

        widened = _base_spec()
        _post_body(widened)["properties"]["status"]["enum"].append("lost")
        report = diff_openapi(_base_spec(), widened)
        self.assertEqual(
            _kinds(report),
            [("post", "requestBody/application/json/properties/status", "enum_widened", False)],
        )

    def test_nested_request_schema_diff(self) -> None:
        candidate = _base_spec()
        owner = _post_body(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        owner["properties"]["email"]["type"] = "object"
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("post", "requestBody/application/json/properties/owner/properties/email", "type_changed", True),
                ("post", "requestBody/application/json/properties/owner/properties/phone", "property_added", True),
            ],
        )

    def test_removed_response_property_through_ref_and_items_is_breaking(self) -> None:
        candidate = _base_spec()
        pet = candidate["components"]["schemas"]["Pet"]
        del pet["properties"]["name"]
        pet["properties"]["tags"]["items"]["properties"] = {"color": {"type": "string"}}
        report = diff_openapi(_base_spec(), candidate)
        prefix = "responses/200/application/json/items/properties"
        self.assertEqual(
            _kinds(report),
            [
                ("get", f"{prefix}/name", "property_removed", True),
                ("get", f"{prefix}/tags/items/properties/color", "property_added", False),
                ("get", f"{prefix}/tags/items/properties/label", "property_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_required_and_enum_rules_follow_direction(self) -> None:
        candidate = _base_spec()
        pet = candidate["components"]["schemas"]["Pet"]
        pet["required"] = ["name"]
        pet["properties"]["name"]["enum"] = ["rex"]
        report = diff_openapi(_base_spec(), candidate)
        prefix = "responses/200/application/json/items/properties"
        self.assertEqual(
            _kinds(report),
            [
                ("get", f"{prefix}/id", "required_removed", True),
                ("get", f"{prefix}/name", "enum_narrowed", False),
                ("get", f"{prefix}/name", "required_added", False),
            ],
        )

    def test_request_body_and_media_type_changes(self) -> None:
        candidate = _base_spec()
        post = candidate["paths"]["/pets"]["post"]
        content = post["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        candidate["paths"]["/pets/{id}"]["delete"]["requestBody"] = {"content": {}}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("post", "requestBody/application/json", "media_type_removed", True),
                ("post", "requestBody/application/xml", "media_type_added", False),
                ("delete", "requestBody", "request_body_added", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        base = _base_spec()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("get", "responses/200/application/json/items/properties/age", "property_added", False)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        _post_body(candidate)["required"] = ["name", "status"]
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        first = diff_openapi(_base_spec(), candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(_base_spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/a", "get"), ("/pets", "get"), ("/pets", "post"), ("/pets/{id}", "delete")],
        )
        self.assertIsInstance(first.changes[0], ApiChange)
        self.assertTrue(first.to_dict()["has_breaking_changes"])

    def test_rejects_non_mapping_specs(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()

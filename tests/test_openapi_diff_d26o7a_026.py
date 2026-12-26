import copy
import unittest

from repo_ready.openapi_diff_d26o7a_026 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "parameters": [{"name": "X-Trace", "in": "header"}],
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "id": {"type": "string"},
                                                "status": {"type": "string", "enum": ["available", "sold"]},
                                                "owner": {
                                                    "type": "object",
                                                    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                                                },
                                            },
                                        },
                                    }
                                }
                            }
                        },
                        "404": {"description": "missing"},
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
                                        "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                                        "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {"delete": {"responses": {"204": {"description": "gone"}}}},
        },
    }


def _kinds(report) -> list[tuple[str, str]]:
    return [(change.location, change.kind) for change in report.changes]


class TestDiffOpenapi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)
        self.paths = self.candidate["paths"]
        self.request = self.paths["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        self.response_item = self.paths["/pets"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "items"
        ]

    def diff(self):
        return diff_openapi(self.base, self.candidate)

    def test_identical_documents_have_no_changes(self) -> None:
        report = self.diff()
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking_and_not_expanded(self) -> None:
        del self.paths["/pets/{id}"]
        report = self.diff()
        self.assertEqual(_kinds(report), [("/pets/{id}", "path_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        del self.paths["/pets"]["post"]
        self.assertEqual(_kinds(self.diff()), [("/pets POST", "operation_removed")])
        self.assertTrue(self.diff().has_breaking_changes)

    def test_added_path_and_operation_are_not_breaking(self) -> None:
        self.paths["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.paths["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = self.diff()
        self.assertEqual(
            _kinds(report), [("/owners", "path_added"), ("/pets/{id} GET", "operation_added")]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking_added_is_not(self) -> None:
        responses = self.paths["/pets"]["get"]["responses"]
        del responses["404"]
        responses[500] = {"description": "error"}
        report = self.diff()
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [
                ("/pets GET response 404", "response_removed", True),
                ("/pets GET response 500", "response_added", False),
            ],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        self.paths["/pets"]["get"]["parameters"].append({"name": "tenant", "in": "query", "required": True})
        report = self.diff()
        self.assertEqual(_kinds(report), [("/pets GET parameter query:tenant", "parameter_added_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        self.paths["/pets"]["get"]["parameters"][0]["required"] = True
        report = self.diff()
        self.assertEqual(_kinds(report), [("/pets GET parameter query:limit", "parameter_became_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_operation_parameter_overrides_path_level_parameter(self) -> None:
        self.paths["/pets"]["post"]["parameters"] = [{"name": "X-Trace", "in": "header", "required": True}]
        self.assertEqual(
            _kinds(self.diff()), [("/pets POST parameter header:X-Trace", "parameter_became_required")]
        )

    def test_optional_parameter_added_or_removed_is_not_breaking(self) -> None:
        self.paths["/pets"]["get"]["parameters"] = [{"name": "offset", "in": "query"}]
        report = self.diff()
        self.assertEqual(
            _kinds(report),
            [
                ("/pets GET parameter query:limit", "parameter_removed"),
                ("/pets GET parameter query:offset", "parameter_added_optional"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.request["properties"]["nickname"] = {"type": "string"}
        self.response_item["properties"]["age"] = {"type": "integer"}
        report = self.diff()
        self.assertEqual(
            _kinds(report),
            [
                ("/pets GET response 200 application/json [].age", "response_property_added"),
                ("/pets POST request application/json nickname", "request_property_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.request["properties"]["chip"] = {"type": "string"}
        self.request["required"] = ["name", "kind", "chip"]
        report = self.diff()
        self.assertEqual(
            _kinds(report),
            [
                ("/pets POST request application/json chip", "request_property_required"),
                ("/pets POST request application/json kind", "request_property_required"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_widened_is_not(self) -> None:
        self.request["properties"]["kind"]["enum"] = ["cat", "dog"]
        self.response_item["properties"]["status"]["enum"] = ["available", "sold", "pending"]
        report = self.diff()
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [
                ("/pets GET response 200 application/json [].status", "enum_widened", False),
                ("/pets POST request application/json kind", "enum_narrowed", True),
            ],
        )
        self.assertIn('"bird"', report.changes[1].message)

    def test_parameter_enum_narrowing_is_breaking(self) -> None:
        self.paths["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        report = self.diff()
        self.assertEqual(_kinds(report), [("/pets GET parameter query:limit", "enum_narrowed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        del self.response_item["properties"]["id"]
        report = self.diff()
        self.assertEqual(
            _kinds(report), [("/pets GET response 200 application/json [].id", "response_property_removed")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diffs_are_reported_with_dotted_locations(self) -> None:
        del self.response_item["properties"]["owner"]["properties"]["email"]
        self.response_item["properties"]["owner"]["properties"]["phone"] = {"type": "string"}
        owner = self.request["properties"]["owner"]
        owner["properties"]["address"] = {
            "type": "object",
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        }
        owner["required"] = ["name"]
        report = self.diff()
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [
                ("/pets GET response 200 application/json [].owner.email", "response_property_removed", True),
                ("/pets GET response 200 application/json [].owner.phone", "response_property_added", False),
                ("/pets POST request application/json owner.address", "request_property_added", False),
                ("/pets POST request application/json owner.name", "request_property_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.paths["/pets/{id}"]
        del self.paths["/pets"]["get"]["responses"]["404"]
        self.request["properties"]["zeta"] = {"type": "string"}
        self.request["properties"]["alpha"] = {"type": "string"}
        first = self.diff()
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))

    def test_to_dict_reports_gate_verdict(self) -> None:
        del self.paths["/pets"]["post"]
        payload = self.diff().to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "operation_removed")
        self.assertIs(payload["changes"][0]["breaking"], True)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(self.base, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()

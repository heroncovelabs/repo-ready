import copy
import unittest

from repo_ready.openapi_diff_d27o9b_150 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffReport,
    diff_openapi,
)


def _spec(paths):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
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
                "requestBody": {
                    "required": True,
                    **_json(
                        {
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
                        }
                    ),
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report, DiffReport(()))
        self.assertFalse(report.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/users/{id}", "", "", "path_removed", BREAKING)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "operation_removed", BREAKING)],
        )

    def test_added_path_and_method_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/health", "", "", "path_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        self.assertEqual(
            [(c.method, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [("delete", "required_parameter_added"), ("get", "required_parameter_added")],
        )


class TestRequestBody(unittest.TestCase):
    def _post_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._post_schema(candidate)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", "requestBody.application/json.team",
                    "required_field_added", BREAKING,
                )
            ],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["required"].append("role")
        self.assertEqual(
            [c.kind for c in diff_openapi(BASE, candidate).changes], ["field_became_required"]
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "property_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._post_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(BASE, narrowed)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in report.changes],
            [("requestBody.application/json.role", "enum_narrowed", BREAKING)],
        )
        self.assertIn("'guest'", report.changes[0].message)

        widened = copy.deepcopy(BASE)
        self._post_schema(widened)["properties"]["role"]["enum"].append("owner")
        report = diff_openapi(BASE, widened)
        self.assertEqual([c.kind for c in report.changes], ["enum_widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_schema_diffs(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = self._post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in diff_openapi(BASE, candidate).changes],
            [
                ("requestBody.application/json.address.city", "type_changed", BREAKING),
                ("requestBody.application/json.address.zip", "required_field_added", BREAKING),
            ],
        )

    def test_required_request_body_added_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = {
            "required": True,
            **_json({"type": "object"}),
        }
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "requestBody", "request_body_added", BREAKING)],
        )


class TestResponses(unittest.TestCase):
    def _item_schema(self, spec):
        return spec["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["items"]

    def test_removed_status_code_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "responses.400", "response_removed", BREAKING),
                ("/users", "post", "responses.409", "response_added", NON_BREAKING),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del self._item_schema(candidate)["properties"]["email"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "/users", "get", "responses.200.application/json[].email",
                    "property_removed", BREAKING,
                )
            ],
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._item_schema(candidate)["properties"]["name"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in report.changes], [("property_added", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_int_status_codes_match_string_keys(self) -> None:
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/users/{id}"]["get"]["responses"]
        responses[200] = responses.pop("200")
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_order_independent(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        candidate["paths"]["/admin"] = {"get": {}}
        reordered = {"paths": dict(reversed(list(candidate["paths"].items())))}

        report = diff_openapi(BASE, candidate)
        self.assertEqual(list(report.changes), sorted(report.changes))
        self.assertEqual(report, diff_openapi(BASE, reordered))
        self.assertEqual([c.path for c in report.changes], ["/admin", "/users", "/users/{id}"])
        self.assertEqual(len(report.breaking), 2)
        self.assertTrue(report.has_breaking_changes)

    def test_change_to_dict(self) -> None:
        change = Change("/a", "get", "", "operation_removed", BREAKING, "GET /a was removed")
        self.assertEqual(
            change.to_dict(),
            {
                "path": "/a",
                "method": "get",
                "location": "",
                "kind": "operation_removed",
                "severity": BREAKING,
                "message": "GET /a was removed",
            },
        )


if __name__ == "__main__":
    unittest.main()

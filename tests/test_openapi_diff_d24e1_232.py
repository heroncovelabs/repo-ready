import copy
import unittest

from repo_ready.openapi_diff_d24e1_232 import (
    BREAKING,
    CHANGE_KINDS,
    NON_BREAKING,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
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
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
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


def _candidate():
    return copy.deepcopy(BASE)


def _user(candidate):
    return candidate["components"]["schemas"]["User"]


def _records(report):
    return [(c.kind, c.path, c.method, c.location) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = compare_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("path_removed", "/health", None, "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("response_status_removed", "/users", "post", "responses.400")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"name": {"type": "string"}}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("response_field_removed", "/users/{id}", "get",
                 "responses.200.application/json.address"),
                ("response_field_removed", "/users/{id}", "get",
                 "responses.200.application/json.role"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["get"]["parameters"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("parameter_removed", "/users", "get", "parameters.query.limit")]
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Probe", "in": "header", "required": True}
        ]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("parameter_required", "/health", "get", "parameters.header.X-Probe")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("parameter_required", "/users", "get", "parameters.query.limit")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_path_parameter_is_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Region"}
        ]
        candidate["components"]["parameters"] = {"Region": {"name": "region", "in": "path"}}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("parameter_required", "/health", "get", "parameters.path.region")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("parameter_added", "/users", "get", "parameters.query.cursor")]
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        _user(candidate)["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertIn(
            ("request_field_added", "/users", "post", "requestBody.application/json.nickname"),
            _records(report),
        )
        self.assertTrue(all(c.severity == NON_BREAKING for c in report.changes))

    def test_new_required_request_field(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            {**copy.deepcopy(USER), "required": ["name", "email"],
             "properties": {**USER["properties"], "email": {"type": "string"}}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("request_field_required", "/users", "post", "requestBody.application/json.email")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_becomes_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            {**copy.deepcopy(USER), "required": ["name", "role"]}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("request_field_required", "/users", "post", "requestBody.application/json.role")],
        )

    def test_narrowed_request_enum(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(copy.deepcopy(USER))
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        schema["application/json"]["schema"]["properties"]["role"]["enum"] = ["admin", "member"]
        report = compare_openapi(BASE, candidate)
        [change] = report.changes
        self.assertEqual(change.kind, "request_enum_narrowed")
        self.assertEqual(change.location, "requestBody.application/json.role")
        self.assertIn("'guest'", change.message)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(copy.deepcopy(USER))
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]
        schema["application/json"]["schema"]["properties"]["role"]["enum"].append("owner")
        report = compare_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["request_enum_widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_parameter_enum(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        ]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["parameters"][0]["schema"]["enum"] = ["asc"]
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _records(report), [("request_enum_narrowed", "/a", "get", "parameters.query.sort")]
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        _user(candidate)["properties"]["name"] = {"type": "integer"}
        report = compare_openapi(BASE, candidate)
        kinds = {c.kind for c in report.changes}
        self.assertEqual(kinds, {"request_type_changed", "response_type_changed"})
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = _candidate()
        del _user(candidate)["properties"]["address"]["properties"]["zip"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("response_field_removed", "/users", "get",
                 "responses.200.application/json[].address.zip"),
                ("request_field_removed", "/users", "post",
                 "requestBody.application/json.address.zip"),
                ("response_field_removed", "/users", "post",
                 "responses.201.application/json.address.zip"),
                ("response_field_removed", "/users/{id}", "get",
                 "responses.200.application/json.address.zip"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_required_request_field(self) -> None:
        candidate = _candidate()
        address = _user(candidate)["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        report = compare_openapi(BASE, candidate)
        self.assertIn(
            ("request_field_required", "/users", "post",
             "requestBody.application/json.address.country"),
            _records(report),
        )
        self.assertIn(
            ("response_field_added", "/users", "post",
             "responses.201.application/json.address.country"),
            _records(report),
        )
        self.assertEqual([c.kind for c in report.breaking_changes], ["request_field_required"])

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("response_field_added", "/tree", "get", "responses.200.application/json.label")],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("response_status_added", "/health", "get", "responses.503"),
                ("operation_added", "/health", "head", ""),
                ("path_added", "/teams", None, ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {}}
        first = compare_openapi(BASE, candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = compare_openapi(BASE, {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            _records(first),
            [
                ("path_added", "/a", None, ""),
                ("path_removed", "/health", None, ""),
                ("parameter_required", "/users", "get", "parameters.query.limit"),
                ("operation_removed", "/users/{id}", "delete", ""),
            ],
        )

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        payload = compare_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertEqual(payload["changes"][0]["severity"], BREAKING)

    def test_every_kind_has_a_severity(self) -> None:
        self.assertTrue(set(CHANGE_KINDS.values()) <= {BREAKING, NON_BREAKING})


if __name__ == "__main__":
    unittest.main()

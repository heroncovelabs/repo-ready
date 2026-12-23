import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import BREAKING, NON_BREAKING, diff_openapi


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
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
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


def _records(diff):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in diff.changes]


def _candidate():
    return copy.deepcopy(BASE)


def _user(candidate):
    return candidate["components"]["schemas"]["User"]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, _candidate())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": None}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_path_removed(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [(BREAKING, "path_removed", "/health", None, "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_operation_removed(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", "")],
        )

    def test_response_status_removed(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "response_status_removed", "/users", "post", "response:400")],
        )

    def test_response_property_removed(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["responses"]["200"] = _json({"type": "object"})
        base = copy.deepcopy(BASE)
        base["paths"]["/health"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"status": {"type": "string"}}}
        )
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [(BREAKING, "response_property_removed", "/health", "get",
              "response:200:application/json:status")],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Trace", "in": "header", "required": True}
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_newly_required", "/health", "get", "parameter:header:X-Trace")],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_newly_required", "/users", "get", "parameter:query:limit")],
        )

    def test_new_required_request_field(self) -> None:
        candidate = _candidate()
        post = candidate["paths"]["/users"]["post"]
        post["requestBody"] = _json(
            {"type": "object", "required": ["name", "email"],
             "properties": {**USER["properties"], "email": {"type": "string"}}}
        )
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_field_newly_required", "/users", "post",
              "request:application/json:email")],
        )

    def test_request_body_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_body_newly_required", "/users", "post", "request")],
        )


class TestNonBreakingAdditions(unittest.TestCase):
    def test_additive_optional_fields(self) -> None:
        candidate = _candidate()
        _user(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        candidate["paths"]["/version"] = {"get": {"responses": {"200": {}}}}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter:query:q"),
                (NON_BREAKING, "response_property_added", "/users", "get",
                 "response:200:application/json:[].nickname"),
                (NON_BREAKING, "response_status_added", "/users", "get", "response:404"),
                (NON_BREAKING, "request_field_added", "/users", "post",
                 "request:application/json:nickname"),
                (NON_BREAKING, "response_property_added", "/users", "post",
                 "response:201:application/json:nickname"),
                (NON_BREAKING, "response_property_added", "/users/{id}", "get",
                 "response:200:application/json:nickname"),
                (NON_BREAKING, "operation_added", "/users/{id}", "patch", ""),
                (NON_BREAKING, "path_added", "/version", None, ""),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_and_removed_property(self) -> None:
        candidate = _candidate()
        address = _user(candidate)["properties"]["address"]
        address["required"] = ["zip"]
        del address["properties"]["city"]
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            (BREAKING, "request_field_newly_required", "/users", "post",
             "request:application/json:address.zip"),
            _records(diff),
        )
        self.assertIn(
            (BREAKING, "response_property_removed", "/users", "get",
             "response:200:application/json:[].address.city"),
            _records(diff),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_and_widened_enum(self) -> None:
        candidate = _candidate()
        _user(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        records = _records(diff_openapi(BASE, candidate))
        location = "request:application/json:role"
        self.assertIn((BREAKING, "enum_narrowed", "/users", "post", location), records)
        self.assertIn((NON_BREAKING, "enum_widened", "/users", "post", location), records)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"children": {
            "type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        base = _spec({"/tree": {"get": {"responses": {"200": _json(
            {"$ref": "#/components/schemas/Node"})}}}}, components={"schemas": {"Node": node}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [(NON_BREAKING, "response_property_added", "/tree", "get",
              "response:200:application/json:label")],
        )


class TestDeterminism(unittest.TestCase):
    def test_sorted_regardless_of_key_order(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        reordered = {**candidate, "paths": dict(reversed(list(candidate["paths"].items())))}
        first, second = diff_openapi(BASE, candidate), diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/health", "/users"])
        self.assertEqual(first.changes[0].to_dict()["kind"], "path_removed")


if __name__ == "__main__":
    unittest.main()

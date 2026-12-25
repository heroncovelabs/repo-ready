import unittest

from repo_ready.openapi_diff_d25o3_077 import (
    BREAKING,
    NON_BREAKING,
    compare_specs,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def get_op(params=None, responses=None) -> dict:
    op: dict = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    return {"get": op}


def post_body(schema: dict) -> dict:
    return {
        "post": {
            "requestBody": {
                "content": {"application/json": {"schema": schema}}
            },
            "responses": {"201": {"description": "created"}},
        }
    }


def kinds(report) -> list[str]:
    return [change.kind for change in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        base = spec({"/pets": get_op()})
        report = compare_specs(base, spec({"/pets": get_op()}))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = spec({"/pets": get_op(), "/owners": get_op()})
        report = compare_specs(base, spec({"/pets": get_op()}))
        self.assertTrue(report.has_breaking_changes)
        change = report.changes[0]
        self.assertEqual(change.kind, "path-removed")
        self.assertEqual(change.path, "/owners")
        self.assertEqual(change.severity, BREAKING)

    def test_added_path_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        report = compare_specs(base, spec({"/pets": get_op(), "/owners": get_op()}))
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(kinds(report), ["path-added"])
        self.assertEqual(report.changes[0].path, "/owners")

    def test_removed_operation_is_breaking(self) -> None:
        base = spec({"/pets": {**get_op(), **post_body({"type": "object"})}})
        report = compare_specs(base, spec({"/pets": get_op()}))
        self.assertEqual(kinds(report), ["operation-removed"])
        self.assertEqual(report.changes[0].method, "post")
        self.assertTrue(report.has_breaking_changes)

    def test_added_operation_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        added = {"post": {"responses": {"201": {"description": "created"}}}}
        report = compare_specs(base, spec({"/pets": {**get_op(), **added}}))
        self.assertEqual(kinds(report), ["operation-added"])
        self.assertEqual(report.changes[0].severity, NON_BREAKING)
        self.assertEqual(report.changes[0].method, "post")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        base = spec({"/pets": get_op(responses={
            "200": {"description": "ok"}, "404": {"description": "missing"}})})
        report = compare_specs(base, spec({"/pets": get_op()}))
        self.assertEqual(kinds(report), ["response-removed"])
        self.assertEqual(report.changes[0].location, "response 404")
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_status_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        report = compare_specs(base, spec({"/pets": get_op(responses={
            "200": {"description": "ok"}, "404": {"description": "missing"}})}))
        self.assertEqual(kinds(report), ["response-added"])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        params = [{"name": "tenant", "in": "header", "required": True}]
        report = compare_specs(base, spec({"/pets": get_op(params=params)}))
        self.assertEqual(kinds(report), ["parameter-required-added"])
        self.assertEqual(report.changes[0].severity, BREAKING)
        self.assertEqual(report.changes[0].location, "header")

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        params = [{"name": "limit", "in": "query"}]
        report = compare_specs(base, spec({"/pets": get_op(params=params)}))
        self.assertEqual(kinds(report), ["parameter-added"])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_parameter_becoming_required_is_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[{"name": "q", "in": "query"}])})
        cand = spec({"/pets": get_op(params=[
            {"name": "q", "in": "query", "required": True}])})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["parameter-required-added"])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[{"name": "q", "in": "query"}])})
        report = compare_specs(base, spec({"/pets": get_op()}))
        self.assertEqual(kinds(report), ["parameter-removed"])
        self.assertTrue(report.has_breaking_changes)

    def test_same_name_different_location_is_a_different_parameter(self) -> None:
        base = spec({"/pets": get_op(params=[{"name": "id", "in": "query"}])})
        cand = spec({"/pets": get_op(params=[{"name": "id", "in": "path"}])})
        report = compare_specs(base, cand)
        # Sorted by location: "path" sorts before "query".
        self.assertEqual(kinds(report), ["parameter-added", "parameter-removed"])
        self.assertEqual(report.changes[0].location, "path")
        self.assertEqual(report.changes[1].location, "query")

    def test_parameter_without_name_raises(self) -> None:
        base = spec({"/pets": get_op(params=[{"in": "query"}])})
        with self.assertRaises(ValueError):
            compare_specs(base, base)


class TestRequestSchemas(unittest.TestCase):
    def test_newly_required_field_is_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object", "properties": {"name": {"type": "string"}}})})
        cand = spec({"/pets": post_body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["age"]})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-required-added"])
        self.assertEqual(report.changes[0].detail, "body.age: field added")
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object", "properties": {"name": {"type": "string"}}})})
        cand = spec({"/pets": post_body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-added"])
        self.assertEqual(report.changes[0].severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object", "properties": {"name": {"type": "string"}}})})
        cand = spec({"/pets": post_body({
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"]})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-required-added"])
        self.assertEqual(report.changes[0].detail, "body.name: became required")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_field_is_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object", "properties": {"name": {"type": "string"}}})})
        cand = spec({"/pets": post_body({"type": "object", "properties": {}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-removed"])
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})})
        cand = spec({"/pets": post_body({
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red"]}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["enum-narrowed"])
        self.assertEqual(report.changes[0].severity, BREAKING)
        self.assertIn("'blue'", report.changes[0].detail)

    def test_widened_enum_is_non_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red"]}}})})
        cand = spec({"/pets": post_body({
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["enum-widened"])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_object_field_diff(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object",
            "properties": {"owner": {
                "type": "object",
                "properties": {"email": {"type": "string"}}}}})})
        cand = spec({"/pets": post_body({
            "type": "object",
            "properties": {"owner": {
                "type": "object",
                "properties": {"email": {"type": "string"}},
                "required": ["email"]}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-required-added"])
        self.assertEqual(report.changes[0].detail, "body.owner.email: became required")
        self.assertTrue(report.has_breaking_changes)

    def test_nested_array_items_diff(self) -> None:
        base = spec({"/pets": post_body({
            "type": "array",
            "items": {"type": "object", "properties": {"tag": {"type": "string"}}}})})
        cand = spec({"/pets": post_body({
            "type": "array",
            "items": {"type": "object", "properties": {}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-removed"])
        self.assertEqual(report.changes[0].detail, "body[].tag: field removed")

    def test_type_change_is_breaking(self) -> None:
        base = spec({"/pets": post_body({
            "type": "object", "properties": {"age": {"type": "integer"}}})})
        cand = spec({"/pets": post_body({
            "type": "object", "properties": {"age": {"type": "string"}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["type-changed"])
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_removed_is_non_breaking(self) -> None:
        base = spec({"/pets": post_body({"type": "object"})})
        cand = spec({"/pets": {"post": {"responses": {"201": {"description": "c"}}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["request-body-removed"])
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_added_is_breaking(self) -> None:
        base = spec({"/pets": {"post": {"responses": {"201": {"description": "c"}}}}})
        cand = spec({"/pets": post_body({"type": "object"})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["request-body-added"])
        self.assertTrue(report.has_breaking_changes)


class TestResponseSchemas(unittest.TestCase):
    def _resp(self, props: dict) -> dict:
        return spec({"/pets": get_op(responses={"200": {
            "description": "ok",
            "content": {"application/json": {"schema": {
                "type": "object", "properties": props}}}}})})

    def test_removed_response_property_is_breaking(self) -> None:
        base = self._resp({"id": {"type": "integer"}, "name": {"type": "string"}})
        cand = self._resp({"id": {"type": "integer"}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-removed"])
        self.assertEqual(report.changes[0].location, "response 200")
        self.assertEqual(report.changes[0].detail, "response 200.name: field removed")
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._resp({"id": {"type": "integer"}})
        cand = self._resp({"id": {"type": "integer"}, "name": {"type": "string"}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-added"])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_response_property_removed_is_breaking(self) -> None:
        base = self._resp({"owner": {"type": "object", "properties": {
            "id": {"type": "integer"}, "email": {"type": "string"}}}})
        cand = self._resp({"owner": {"type": "object", "properties": {
            "id": {"type": "integer"}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), ["field-removed"])
        self.assertEqual(
            report.changes[0].detail, "response 200.owner.email: field removed"
        )
        self.assertTrue(report.has_breaking_changes)


class TestReportShape(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self) -> None:
        base = spec({"/z": get_op(), "/a": get_op()})
        cand = spec({"/m": get_op()})
        forward = compare_specs(base, cand)
        backward = compare_specs(
            {"paths": dict(reversed(list(base["paths"].items())))}, cand
        )
        self.assertEqual(forward, backward)
        # Sorted by path first: /a, /m, /z.
        self.assertEqual(
            [c.path for c in forward.changes], ["/a", "/m", "/z"]
        )
        self.assertEqual(
            [c.kind for c in forward.changes],
            ["path-removed", "path-added", "path-removed"],
        )

    def test_breaking_and_non_breaking_partitions(self) -> None:
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(params=[{"name": "x", "in": "query"}]),
                     "/new": get_op()})
        report = compare_specs(base, cand)
        self.assertEqual(report.breaking_changes, ())
        self.assertEqual(len(report.non_breaking_changes), 2)
        self.assertFalse(report.has_breaking_changes)

    def test_empty_specs_are_clean(self) -> None:
        report = compare_specs({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_mapping_spec_raises(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs([], {})
        with self.assertRaises(TypeError):
            compare_specs({}, "spec")

    def test_non_mapping_paths_raises(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs({"paths": []}, {})


if __name__ == "__main__":
    unittest.main()

import unittest

from repo_ready.openapi_diff_d26o8b_126 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffReport,
    compare_specs,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def get_op(params=None, responses=None) -> dict:
    op: dict = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    return {"get": op}


def kinds(report: DiffReport) -> list[tuple[str, str]]:
    return [(c.kind, c.severity) for c in report.changes]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = spec({"/pets": get_op(), "/owners": get_op()})
        cand = spec({"/pets": get_op()})
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            report.changes,
            (Change("paths./owners", "path.removed", BREAKING, "path '/owners' removed"),),
        )

    def test_removed_method_is_breaking(self) -> None:
        base = spec({"/pets": {"get": {}, "delete": {}}})
        cand = spec({"/pets": {"get": {}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("operation.removed", BREAKING)])
        self.assertEqual(report.changes[0].location, "paths./pets.delete")

    def test_removed_response_status_is_breaking(self) -> None:
        base = spec({"/a": get_op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})})
        cand = spec({"/a": get_op(responses={"200": {"description": "ok"}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response.removed", BREAKING)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_status_is_non_breaking(self) -> None:
        base = spec({"/a": get_op(responses={"200": {"description": "ok"}})})
        cand = spec({"/a": get_op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response.added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        def resp(props: dict) -> dict:
            return {"200": {"description": "ok", "content": {"application/json": {
                "schema": {"type": "object", "properties": props}}}}}

        base = spec({"/a": get_op(responses=resp({"id": {"type": "string"}, "name": {"type": "string"}}))})
        cand = spec({"/a": get_op(responses=resp({"id": {"type": "string"}}))})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./a.get.responses.200.name", "response.property.removed",
                    BREAKING, "response property 'name' removed"),),
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[])})
        cand = spec({"/pets": get_op(params=[{"name": "limit", "in": "query", "required": True}])})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./pets.get.parameters.limit:query", "parameter.required_added",
                    BREAKING, "new required parameter 'limit:query'"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_query_param_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[])})
        cand = spec({"/pets": get_op(params=[{"name": "limit", "in": "query"}])})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter.optional_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_param_becoming_required_is_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[{"name": "q", "in": "query"}])})
        cand = spec({"/pets": get_op(params=[{"name": "q", "in": "query", "required": True}])})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter.became_required", BREAKING)])

    def test_removed_param_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op(params=[{"name": "q", "in": "query"}])})
        cand = spec({"/pets": get_op(params=[])})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter.removed", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameter_is_required_by_default(self) -> None:
        base = spec({"/pets/{id}": get_op(params=[])})
        cand = spec({"/pets/{id}": get_op(params=[{"name": "id", "in": "path"}])})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter.required_added", BREAKING)])

    def test_invalid_parameter_location_raises(self) -> None:
        base = spec({"/pets": get_op(params=[])})
        cand = spec({"/pets": get_op(params=[{"name": "x", "in": "body"}])})
        with self.assertRaises(ValueError):
            compare_specs(base, cand)

    def test_empty_parameter_name_raises(self) -> None:
        base = spec({"/pets": get_op(params=[])})
        cand = spec({"/pets": get_op(params=[{"name": "", "in": "query"}])})
        with self.assertRaises(ValueError):
            compare_specs(base, cand)


def body_spec(schema: dict) -> dict:
    return spec({"/users": {"post": {
        "requestBody": {"content": {"application/json": {"schema": schema}}},
        "responses": {"201": {"description": "created"}},
    }}})


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./users.post.requestBody.email", "request.field.required_added",
                    BREAKING, "new required request field 'email'"),),
        )

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request.field.optional_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request.field.became_required", BREAKING)])

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}})
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request.field.removed", NON_BREAKING)])

    def test_request_body_added_reports_fields_as_optional_additions(self) -> None:
        base = spec({"/users": {"post": {"responses": {"201": {"description": "c"}}}}})
        cand = body_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request.field.optional_added", NON_BREAKING)])


class TestEnumsAndNestedSchemas(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {
            "status": {"type": "string", "enum": ["open", "closed", "pending"]}}})
        cand = body_spec({"type": "object", "properties": {
            "status": {"type": "string", "enum": ["open", "closed"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./users.post.requestBody.status", "enum.narrowed", BREAKING,
                    "enum values removed: [\"'pending'\"]"),),
        )

    def test_widened_enum_is_non_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {
            "status": {"type": "string", "enum": ["open"]}}})
        cand = body_spec({"type": "object", "properties": {
            "status": {"type": "string", "enum": ["open", "closed"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("enum.widened", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_object_required_field_is_breaking(self) -> None:
        base = body_spec({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
        cand = body_spec({"type": "object", "properties": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./users.post.requestBody.address.zip",
                    "request.field.required_added", BREAKING,
                    "new required request field 'zip'"),),
        )

    def test_nested_array_items_property_removed_is_breaking_for_response(self) -> None:
        def resp(item_props: dict) -> dict:
            return {"200": {"description": "ok", "content": {"application/json": {"schema": {
                "type": "array",
                "items": {"type": "object", "properties": item_props}}}}}}

        base = spec({"/a": get_op(responses=resp({"id": {"type": "string"}, "tag": {"type": "string"}}))})
        cand = spec({"/a": get_op(responses=resp({"id": {"type": "string"}}))})
        report = compare_specs(base, cand)
        self.assertEqual(
            report.changes,
            (Change("paths./a.get.responses.200.items.tag", "response.property.removed",
                    BREAKING, "response property 'tag' removed"),),
        )


class TestAdditiveAndDeterminism(unittest.TestCase):
    def test_added_path_and_operation_are_non_breaking(self) -> None:
        base = spec({"/a": get_op()})
        cand = spec({"/a": {**get_op(), "post": {"responses": {"200": {"description": "ok"}}}}, "/b": get_op()})
        report = compare_specs(base, cand)
        self.assertEqual(
            kinds(report),
            [("operation.added", NON_BREAKING), ("path.added", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_identical_specs_have_no_changes(self) -> None:
        base = spec({"/a": get_op(params=[{"name": "q", "in": "query"}])})
        report = compare_specs(base, base)
        self.assertEqual(report, DiffReport(changes=()))
        self.assertFalse(report.has_breaking_changes)

    def test_empty_specs_have_no_changes(self) -> None:
        report = compare_specs({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = spec({"/z": get_op(), "/a": get_op()})
        cand = spec({"/m": get_op()})
        first = compare_specs(base, cand)
        second = compare_specs(base, cand)
        self.assertEqual(first, second)
        locations = [c.location for c in first.changes]
        self.assertEqual(locations, sorted(locations))
        self.assertEqual(len(first.breaking), 2)
        self.assertEqual(len(first.non_breaking), 1)

    def test_malformed_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs([], {})
        with self.assertRaises(TypeError):
            compare_specs({"paths": []}, {})
        with self.assertRaises(ValueError):
            compare_specs({"paths": {"": {}}}, {})


if __name__ == "__main__":
    unittest.main()

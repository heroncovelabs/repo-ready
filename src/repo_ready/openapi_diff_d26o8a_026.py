"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`compare_openapi` walks a supported subset of
two OpenAPI documents -- paths, HTTP methods, parameters, JSON request body
schemas and responses -- and reports every difference as a
:class:`ChangeRecord` that is either ``breaking`` or ``non-breaking``:

Breaking
    A removed path, method or response status code; a newly required
    parameter or request field (new, or previously optional); a removed
    response property; a narrowed enum (values removed); a changed schema
    ``type``.
Non-breaking
    An added path, method or response status code; a new optional
    parameter or request field; a parameter or request field that is no
    longer required; a removed request field; an added response property;
    a widened enum (values added).

Schemas are compared recursively through ``properties`` and array
``items``, so nested differences are reported with a dotted location such
as ``request.application/json.address.city`` (``[]`` marks array items).
Local ``$ref`` pointers are resolved; a schema reached again through a
cycle is not walked twice.

Records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffResult",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a change to a
    whole path.  ``location`` names the changed element inside the
    operation, or is ``""`` for the operation itself.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(path, method, "", "method_removed", BREAKING, f"{route} was removed")
            elif old_op is None:
                self.add(path, method, "", "method_added", NON_BREAKING, f"{route} was added")
            else:
                old_params = self.parameters(self.base, old_item, _mapping(old_op))
                new_params = self.parameters(self.candidate, new_item, _mapping(new_op))
                self.compare_parameters(path, method, old_params, new_params)
                self.compare_request(path, method, _mapping(old_op), _mapping(new_op))
                self.compare_responses(path, method, _mapping(old_op), _mapping(new_op))

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters") or [], operation.get("parameters") or []):
            for entry in declared:
                parameter = _mapping(_resolve(document, entry))
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r} of {route}"
            if key not in new:
                self.add(
                    path, method, location, "parameter_removed", NON_BREAKING,
                    f"{label} was removed",
                )
            elif key not in old:
                if new[key]:
                    self.add(
                        path, method, location, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        path, method, location, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
            elif new[key] and not old[key]:
                self.add(
                    path, method, location, "parameter_became_required", BREAKING,
                    f"{label} became required",
                )
            elif old[key] and not new[key]:
                self.add(
                    path, method, location, "parameter_became_optional", NON_BREAKING,
                    f"{label} became optional",
                )

    def compare_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        old_content = _mapping(old_body.get("content"))
        new_content = _mapping(new_body.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            _SchemaWalk(self, path, method, request=True).compare(
                f"request.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
            )

    def compare_responses(
        self, path: str, method: str, old_op: Mapping, new_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        old_codes = {str(code): code for code in old_responses}
        new_codes = {str(code): code for code in new_responses}
        for code in sorted(old_codes.keys() - new_codes.keys()):
            self.add(
                path, method, f"responses.{code}", "response_removed", BREAKING,
                f"response {code} of {route} was removed",
            )
        for code in sorted(new_codes.keys() - old_codes.keys()):
            self.add(
                path, method, f"responses.{code}", "response_added", NON_BREAKING,
                f"response {code} of {route} was added",
            )
        for code in sorted(old_codes.keys() & new_codes.keys()):
            old_response = _mapping(_resolve(self.base, old_responses[old_codes[code]]))
            new_response = _mapping(_resolve(self.candidate, new_responses[new_codes[code]]))
            old_content = _mapping(old_response.get("content"))
            new_content = _mapping(new_response.get("content"))
            for media_type in sorted(old_content.keys() & new_content.keys()):
                _SchemaWalk(self, path, method, request=False).compare(
                    f"responses.{code}.{media_type}",
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                )


class _SchemaWalk:
    """Recursive comparison of one request or response schema pair."""

    def __init__(self, differ: _Differ, path: str, method: str, *, request: bool) -> None:
        self.differ = differ
        self.path = path
        self.method = method
        self.request = request
        self.seen: set[tuple[int, int]] = set()

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        route = f"{self.method.upper()} {self.path}"
        self.differ.add(
            self.path, self.method, location, kind, severity, f"{message} in {route}"
        )

    def compare(self, location: str, old: object, new: object) -> None:
        old_schema = _mapping(_resolve(self.differ.base, old))
        new_schema = _mapping(_resolve(self.differ.candidate, new))
        pair = (id(old_schema), id(new_schema))
        if pair in self.seen:
            return
        self.seen.add(pair)

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                location, "type_changed", BREAKING,
                f"type of {location} changed from {old_type!r} to {new_type!r}",
            )
            return

        self.compare_enum(location, old_schema.get("enum"), new_schema.get("enum"))
        self.compare_properties(location, old_schema, new_schema)
        if "items" in old_schema and "items" in new_schema:
            self.compare(f"{location}[]", old_schema["items"], new_schema["items"])

    def compare_enum(self, location: str, old: object, new: object) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                location, "enum_narrowed", BREAKING,
                f"enum of {location} no longer allows {_values(removed)}",
            )
        if added:
            self.add(
                location, "enum_widened", NON_BREAKING,
                f"enum of {location} now also allows {_values(added)}",
            )

    def compare_properties(self, location: str, old: Mapping, new: Mapping) -> None:
        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                if self.request:
                    self.add(field, "request_field_removed", NON_BREAKING, f"{field} was removed")
                else:
                    self.add(field, "response_property_removed", BREAKING, f"{field} was removed")
            elif name not in old_props:
                if not self.request:
                    self.add(field, "response_property_added", NON_BREAKING, f"{field} was added")
                elif name in new_required:
                    self.add(
                        field, "required_request_field_added", BREAKING,
                        f"required {field} was added",
                    )
                else:
                    self.add(
                        field, "optional_request_field_added", NON_BREAKING,
                        f"optional {field} was added",
                    )
            else:
                if self.request and name in new_required and name not in old_required:
                    self.add(
                        field, "request_field_became_required", BREAKING,
                        f"{field} became required",
                    )
                elif self.request and name in old_required and name not in new_required:
                    self.add(
                        field, "request_field_became_optional", NON_BREAKING,
                        f"{field} became optional",
                    )
                self.compare(field, old_props[name], new_props[name])


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _values(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node``; unresolvable ones yield ``None``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return None
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                return None
            node = node[token]
    return node


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The current (published) OpenAPI document as a dict.
        candidate: The proposed OpenAPI document as a dict.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()

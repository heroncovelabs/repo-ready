"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec,
``paths`` -> HTTP methods -> ``parameters``, ``requestBody`` and
``responses``, and returns a :class:`DiffReport` whose ``changes`` are
:class:`ChangeRecord` values and whose ``has_breaking_changes`` is the gate
verdict.

Breaking changes are those that can fail an existing client:

* a removed path, method, response status code or media type;
* a new required parameter, an optional parameter that became required,
  or a request body that became required;
* a new required request field or an existing one that became required;
* a removed response property;
* a narrowed enum (a removed value, or an enum added where none existed);
* a changed schema ``type``.

Additions that clients can ignore (new paths, methods, optional parameters,
optional request fields, response properties, status codes and enum
values) and removed request fields or parameters are non-breaking.

Schemas are compared recursively through ``properties`` and array
``items``.  Local ``$ref`` pointers are resolved; a recursive schema is
compared once per pair of references.  Field locations are dotted, for
example ``requestBody.application/json.user.address.zip`` or
``responses.200.application/json.items[].id``.

Changes are sorted by path, method in :data:`HTTP_METHODS` order,
location and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names the parameter, field or response inside
    the operation and is empty for path- and method-level changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def _sort_key(change: ChangeRecord) -> tuple:
    method_order = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_order, change.location, change.kind)


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emit(
        self, severity: str, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def run(self) -> DiffReport:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.emit(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
            elif path not in old_paths:
                self.emit(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
            else:
                self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffReport(tuple(sorted(self.changes, key=_sort_key)))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.emit(BREAKING, "method_removed", path, method, "", f"{route} was removed")
            elif old_op is None:
                self.emit(NON_BREAKING, "method_added", path, method, "", f"{route} was added")
            else:
                old_params = {
                    **self.parameters(self.base, old_item),
                    **self.parameters(self.base, old_op),
                }
                new_params = {
                    **self.parameters(self.candidate, new_item),
                    **self.parameters(self.candidate, new_op),
                }
                self.diff_parameters(path, method, old_params, new_params)
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(document: Mapping, owner: Mapping) -> dict[tuple[str, str], Mapping]:
        """Map each parameter declared by ``owner`` to its ``(in, name)`` key."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in owner.get("parameters") or ():
            parameter = _mapping(_resolve(document, entry))
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_params: Mapping[tuple[str, str], Mapping],
        new_params: Mapping[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            where, name = key
            location = f"parameters.{where}.{name}"
            label = f"{where} parameter {name!r}"
            if key not in new_params:
                self.emit(NON_BREAKING, "parameter_removed", path, method, location,
                          f"{label} was removed")
                continue
            new_required = _is_required_parameter(new_params[key])
            if key not in old_params:
                if new_required:
                    self.emit(BREAKING, "required_parameter_added", path, method, location,
                              f"required {label} was added")
                else:
                    self.emit(NON_BREAKING, "optional_parameter_added", path, method, location,
                              f"optional {label} was added")
                continue
            if new_required and not _is_required_parameter(old_params[key]):
                self.emit(BREAKING, "parameter_became_required", path, method, location,
                          f"{label} became required")
            self.diff_schema(path, method, location, old_params[key].get("schema"),
                             new_params[key].get("schema"), _REQUEST)

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.emit(BREAKING, "request_body_became_required", path, method, "requestBody",
                      "request body became required")
        self.diff_content(path, method, "requestBody", old_body, new_body, _REQUEST)

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(k): v for k, v in _mapping(old_op.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(new_op.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses.{status}"
            if status not in new_responses:
                self.emit(BREAKING, "response_status_removed", path, method, location,
                          f"response {status} was removed")
            elif status not in old_responses:
                self.emit(NON_BREAKING, "response_status_added", path, method, location,
                          f"response {status} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_responses[status]))
                new_response = _mapping(_resolve(self.candidate, new_responses[status]))
                self.diff_content(path, method, location, old_response, new_response, _RESPONSE)

    def diff_content(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        """Compare the schemas of the media types that ``old`` and ``new`` declare."""
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media in sorted(old_content):
            media_location = f"{location}.{media}"
            if media not in new_content:
                self.emit(BREAKING, "media_type_removed", path, method, media_location,
                          f"media type {media} was removed")
                continue
            self.diff_schema(path, method, media_location, _mapping(old_content[media]).get("schema"),
                             _mapping(new_content[media]).get("schema"), direction)

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        direction: str,
        visiting: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old), _ref(new))
        if refs != (None, None):
            if refs in visiting:
                return
            visiting = visiting | {refs}
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.emit(BREAKING, "type_changed", path, method, location,
                      f"type changed from {old_type!r} to {new_type!r}")
            return
        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                if direction == _RESPONSE:
                    self.emit(BREAKING, "response_property_removed", path, method, field,
                              f"response property {name!r} was removed")
                else:
                    self.emit(NON_BREAKING, "request_field_removed", path, method, field,
                              f"request field {name!r} was removed")
            elif name not in old_props:
                if direction == _RESPONSE:
                    self.emit(NON_BREAKING, "response_property_added", path, method, field,
                              f"response property {name!r} was added")
                elif name in new_required:
                    self.emit(BREAKING, "required_field_added", path, method, field,
                              f"required request field {name!r} was added")
                else:
                    self.emit(NON_BREAKING, "optional_field_added", path, method, field,
                              f"optional request field {name!r} was added")
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.emit(BREAKING, "field_became_required", path, method, field,
                              f"request field {name!r} became required")
                self.diff_schema(path, method, field, old_props[name], new_props[name],
                                 direction, visiting)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}[]", old["items"], new["items"],
                             direction, visiting)

    def diff_enum(self, path: str, method: str, location: str, old: object, new: object) -> None:
        if not isinstance(new, list):
            return
        if not isinstance(old, list):
            self.emit(BREAKING, "enum_narrowed", path, method, location,
                      f"enum {new!r} was added")
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.emit(BREAKING, "enum_narrowed", path, method, location,
                      f"enum values {removed!r} were removed")
        if added:
            self.emit(NON_BREAKING, "enum_widened", path, method, location,
                      f"enum values {added!r} were added")


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` with the changes sorted by path, method,
        location and kind; its ``has_breaking_changes`` is ``True`` when
        any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()

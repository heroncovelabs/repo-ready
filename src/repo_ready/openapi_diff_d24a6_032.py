"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec in a
``base`` and a ``candidate`` document (both plain dicts, as returned by
:func:`json.loads`):

* ``paths`` and their HTTP methods: removing one is breaking, adding one is not.
* Parameters, identified by ``in`` and ``name`` (operation-level parameters
  override path-level ones): a new required parameter, or an optional one that
  became required, is breaking; new optional parameters are not.
* The JSON request body schema of each media type: a new required field, a
  field that became required, a changed ``type`` or a narrowed ``enum`` is
  breaking; additive optional fields and widened enums are not.
* Response status codes and their schemas: a removed status code, a removed
  response property, a property that is no longer required, a changed
  ``type`` or a narrowed ``enum`` is breaking; additions are not.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved, and
recursive schemas are visited once.

The returned :class:`DiffReport` holds the change records sorted by path,
method (in :data:`HTTP_METHODS` order), location, kind and message, so the
result depends only on the documents' contents, plus the
``has_breaking_changes`` gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` points inside the operation, for example
    ``parameters.query.limit`` or ``responses.200.application/json.items[].id``;
    it is empty for path and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple[str, int, str, str, str]:
        return (
            self.path,
            _METHOD_ORDER.get(self.method, -1),
            self.location,
            self.kind,
            self.message,
        )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from ``base`` to ``candidate`` and the gate verdict."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        version = document.get("openapi")
        if version is not None and not str(version).startswith("3."):
            raise ValueError(f"{label} is not an OpenAPI 3.x document: openapi={version!r}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return DiffReport(tuple(sorted(differ.changes, key=Change.sort_key)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _follow(document: Mapping, ref: str) -> object:
    if not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported: {ref!r}")
    node: object = document
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"unresolvable $ref: {ref!r}")
        node = node[part]
    return node


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow ``$ref`` chains; return the target and the last pointer followed."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen:
            raise ValueError(f"circular $ref: {ref!r}")
        seen.add(ref)
        node = _follow(document, ref)
    return node, ref


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(severity, kind, path, method, location, message))

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | cand_paths.keys()):
            if path not in cand_paths:
                self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
            elif path not in base_paths:
                self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
            else:
                base_item, _ = _resolve(self.base, base_paths[path])
                cand_item, _ = _resolve(self.candidate, cand_paths[path])
                self.diff_path_item(path, _mapping(base_item), _mapping(cand_item))

    def diff_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in base_item and method not in cand_item:
                self.add(BREAKING, "operation_removed", path, method, "", f"{label} was removed")
            elif method in cand_item and method not in base_item:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{label} was added")
            elif method in base_item:
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, base_item, base_item[method]),
                    self.parameters(self.candidate, cand_item, cand_item[method]),
                )
                base_op = _mapping(base_item[method])
                cand_op = _mapping(cand_item[method])
                self.diff_request_body(path, method, base_op, cand_op)
                self.diff_responses(path, method, base_op, cand_op)

    @staticmethod
    def parameters(
        document: Mapping, path_item: Mapping, operation: object
    ) -> dict[tuple[str, str], bool]:
        """Map ``(in, name)`` to whether the parameter is required."""
        result: dict[tuple[str, str], bool] = {}
        declared = list(path_item.get("parameters") or [])
        declared += list(_mapping(operation).get("parameters") or [])
        for raw in declared:
            parameter = _mapping(_resolve(document, raw)[0])
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = required
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], bool],
        cand_params: dict[tuple[str, str], bool],
    ) -> None:
        for key in sorted(base_params.keys() | cand_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in cand_params:
                self.add(
                    NON_BREAKING, "parameter_removed", path, method, location,
                    f"{label} was removed",
                )
            elif key not in base_params:
                if cand_params[key]:
                    self.add(
                        BREAKING, "required_parameter_added", path, method, location,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, location,
                        f"optional {label} was added",
                    )
            elif cand_params[key] and not base_params[key]:
                self.add(
                    BREAKING, "parameter_became_required", path, method, location,
                    f"{label} became required",
                )
            elif base_params[key] and not cand_params[key]:
                self.add(
                    NON_BREAKING, "parameter_became_optional", path, method, location,
                    f"{label} became optional",
                )

    def diff_request_body(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        location = "requestBody"
        base_body = _resolve(self.base, base_op.get("requestBody"))[0]
        cand_body = _resolve(self.candidate, cand_op.get("requestBody"))[0]
        if not isinstance(base_body, Mapping) and not isinstance(cand_body, Mapping):
            return
        if not isinstance(cand_body, Mapping):
            self.add(
                BREAKING, "request_body_removed", path, method, location,
                "request body was removed",
            )
            return
        cand_required = cand_body.get("required") is True
        if not isinstance(base_body, Mapping):
            if cand_required:
                self.add(
                    BREAKING, "required_request_body_added", path, method, location,
                    "required request body was added",
                )
            else:
                self.add(
                    NON_BREAKING, "optional_request_body_added", path, method, location,
                    "optional request body was added",
                )
            return
        if cand_required and base_body.get("required") is not True:
            self.add(
                BREAKING, "request_body_became_required", path, method, location,
                "request body became required",
            )
        self.diff_content(path, method, location, base_body, cand_body, _REQUEST)

    def diff_responses(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        base_responses = {str(code): body for code, body in _mapping(base_op.get("responses")).items()}
        cand_responses = {str(code): body for code, body in _mapping(cand_op.get("responses")).items()}
        for code in sorted(base_responses.keys() | cand_responses.keys()):
            location = f"responses.{code}"
            if code not in cand_responses:
                self.add(
                    BREAKING, "response_removed", path, method, location,
                    f"response {code} was removed",
                )
            elif code not in base_responses:
                self.add(
                    NON_BREAKING, "response_added", path, method, location,
                    f"response {code} was added",
                )
            else:
                base_body = _mapping(_resolve(self.base, base_responses[code])[0])
                cand_body = _mapping(_resolve(self.candidate, cand_responses[code])[0])
                self.diff_content(path, method, location, base_body, cand_body, _RESPONSE)

    def diff_content(
        self,
        path: str,
        method: str,
        location: str,
        base_body: Mapping,
        cand_body: Mapping,
        direction: str,
    ) -> None:
        base_content = _mapping(base_body.get("content"))
        cand_content = _mapping(cand_body.get("content"))
        for media in sorted(base_content.keys() | cand_content.keys()):
            media_location = _join(location, media)
            if media not in cand_content:
                self.add(
                    BREAKING, "media_type_removed", path, method, media_location,
                    f"{direction} media type {media} was removed",
                )
            elif media not in base_content:
                self.add(
                    NON_BREAKING, "media_type_added", path, method, media_location,
                    f"{direction} media type {media} was added",
                )
            else:
                self.diff_schema(
                    path,
                    method,
                    media_location,
                    _mapping(base_content[media]).get("schema"),
                    _mapping(cand_content[media]).get("schema"),
                    direction,
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_raw: object,
        cand_raw: object,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base_schema, base_ref = _resolve(self.base, base_raw)
        cand_schema, cand_ref = _resolve(self.candidate, cand_raw)
        refs = (base_ref, cand_ref)
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        if not isinstance(base_schema, Mapping) or not isinstance(cand_schema, Mapping):
            return

        base_type, cand_type = base_schema.get("type"), cand_schema.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self.add(
                BREAKING, "type_changed", path, method, location,
                f"{direction} type changed from {base_type!r} to {cand_type!r}",
            )
            return

        self.diff_enum(path, method, location, base_schema, cand_schema, direction)

        base_props = _mapping(base_schema.get("properties"))
        cand_props = _mapping(cand_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        cand_required = set(cand_schema.get("required") or ())
        for name in sorted(base_props.keys() | cand_props.keys()):
            prop_location = _join(location, name)
            if name not in cand_props:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(
                    severity, "property_removed", path, method, prop_location,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in base_props:
                if direction == _REQUEST and name in cand_required:
                    self.add(
                        BREAKING, "required_property_added", path, method, prop_location,
                        f"required {direction} property {name!r} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_property_added", path, method, prop_location,
                        f"{direction} property {name!r} was added",
                    )
            else:
                self.diff_required(
                    path, method, prop_location, name,
                    name in base_required, name in cand_required, direction,
                )
                self.diff_schema(
                    path, method, prop_location, base_props[name], cand_props[name],
                    direction, seen,
                )

        if "items" in base_schema and "items" in cand_schema:
            self.diff_schema(
                path, method, f"{location}[]", base_schema["items"], cand_schema["items"],
                direction, seen,
            )

    def diff_enum(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: Mapping,
        cand_schema: Mapping,
        direction: str,
    ) -> None:
        base_enum, cand_enum = base_schema.get("enum"), cand_schema.get("enum")
        if cand_enum is None:
            return
        if base_enum is None:
            self.add(
                BREAKING, "enum_narrowed", path, method, location,
                f"{direction} values restricted to enum {list(cand_enum)!r}",
            )
            return
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            self.add(
                BREAKING, "enum_narrowed", path, method, location,
                f"{direction} enum values removed: {removed!r}",
            )
        if added:
            self.add(
                NON_BREAKING, "enum_widened", path, method, location,
                f"{direction} enum values added: {added!r}",
            )

    def diff_required(
        self,
        path: str,
        method: str,
        location: str,
        name: str,
        was_required: bool,
        is_required: bool,
        direction: str,
    ) -> None:
        if was_required == is_required:
            return
        if is_required:
            # A request field clients may omit is now mandatory; a response
            # field that becomes guaranteed is safe for clients.
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            kind, state = "property_became_required", "required"
        else:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            kind, state = "property_became_optional", "optional"
        self.add(
            severity, kind, path, method, location,
            f"{direction} property {name!r} became {state}",
        )

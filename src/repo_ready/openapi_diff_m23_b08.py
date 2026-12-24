"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the following subset of
a ``base`` and a ``candidate`` document (both mappings, as returned by
:func:`json.loads`) and returns an :class:`OpenApiDiff`:

* **paths** and **HTTP methods** — a removed endpoint is breaking, an added
  one is not.
* **parameters** — identified by name and location (``in``).  A new required
  parameter, or an optional one that became required, is breaking; a new
  optional parameter or a removed parameter is not.  A narrowed parameter
  ``enum`` is breaking.
* **request body schemas** — compared per media type, recursing through
  ``properties`` and array ``items``.  A new required field, a field that
  became required, a narrowed ``enum`` and a changed ``type`` are breaking;
  a new optional field, a removed field and a widened ``enum`` are not.
* **response status codes** — a removed status code is breaking, an added
  one is not.  Response schemas of kept status codes are compared per media
  type: a removed property or a changed ``type`` is breaking, an added
  property is not.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are walked once per pair of references.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element inside the operation, such as
    ``parameters.query.limit``, ``request.application/json.address.city`` or
    ``responses.200.application/json.items[].id``; it is ``""`` for endpoint
    changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(
        self, path: str, method: str | None, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(OpenApiChange(path, method, location, kind, breaking, message))

    # -- endpoints ---------------------------------------------------------

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(path, None, "", "path_removed", True, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(path, None, "", "path_added", False, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.add(path, method, "", "operation_added", False, f"{route} was added")
            elif old_op is not None:
                old_params = self.parameters(self.base, old_item, _mapping(old_op))
                new_params = self.parameters(self.candidate, new_item, _mapping(new_op))
                self.diff_parameters(path, method, old_params, new_params)
                self.diff_request(path, method, _mapping(old_op), _mapping(new_op))
                self.diff_responses(path, method, _mapping(old_op), _mapping(new_op))

    # -- parameters --------------------------------------------------------

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to the operation's effective parameters."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
            elif old is None:
                if _is_required(new):
                    self.add(
                        path, method, location, "required_parameter_added", True,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        path, method, location, "optional_parameter_added", False,
                        f"optional {label} was added",
                    )
            else:
                if _is_required(new) and not _is_required(old):
                    self.add(
                        path, method, location, "parameter_became_required", True,
                        f"{label} became required",
                    )
                self.diff_enum(
                    path, method, location,
                    _mapping(_resolve(self.base, old.get("schema"))),
                    _mapping(_resolve(self.candidate, new.get("schema"))),
                )

    # -- request bodies ----------------------------------------------------

    def diff_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_content = _content(self.base, old_op.get("requestBody"))
        new_content = _content(self.candidate, new_op.get("requestBody"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_request_schema(
                path, method, f"request.{media_type}",
                old_content[media_type].get("schema"), new_content[media_type].get("schema"),
                set(),
            )

    def diff_request_schema(
        self, path: str, method: str, location: str, old_raw: object, new_raw: object, seen: set
    ) -> None:
        pair = (_ref(old_raw), _ref(new_raw))
        if pair != (None, None):
            if pair in seen:
                return
            seen = seen | {pair}
        old = _mapping(_resolve(self.base, old_raw))
        new = _mapping(_resolve(self.candidate, new_raw))
        if self.diff_type(path, method, location, old, new):
            return
        self.diff_enum(path, method, location, old, new)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                self.add(
                    path, method, field, "request_field_removed", False,
                    f"request field {field} was removed",
                )
            elif name not in old_props:
                if name in new_required:
                    self.add(
                        path, method, field, "request_required_field_added", True,
                        f"required request field {field} was added",
                    )
                else:
                    self.add(
                        path, method, field, "request_optional_field_added", False,
                        f"optional request field {field} was added",
                    )
            else:
                if name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "request_field_became_required", True,
                        f"request field {field} became required",
                    )
                self.diff_request_schema(
                    path, method, field, old_props[name], new_props[name], seen
                )
        if "items" in old and "items" in new:
            self.diff_request_schema(
                path, method, f"{location}[]", old["items"], new["items"], seen
            )

    # -- responses ---------------------------------------------------------

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _responses(old_op)
        new_responses = _responses(new_op)
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses.{status}"
            old, new = old_responses.get(status), new_responses.get(status)
            if new is None:
                self.add(
                    path, method, location, "response_status_removed", True,
                    f"response status {status} was removed",
                )
            elif old is None:
                self.add(
                    path, method, location, "response_status_added", False,
                    f"response status {status} was added",
                )
            else:
                old_content = _content(self.base, old)
                new_content = _content(self.candidate, new)
                for media_type in sorted(old_content.keys() & new_content.keys()):
                    self.diff_response_schema(
                        path, method, f"{location}.{media_type}",
                        old_content[media_type].get("schema"),
                        new_content[media_type].get("schema"),
                        set(),
                    )

    def diff_response_schema(
        self, path: str, method: str, location: str, old_raw: object, new_raw: object, seen: set
    ) -> None:
        pair = (_ref(old_raw), _ref(new_raw))
        if pair != (None, None):
            if pair in seen:
                return
            seen = seen | {pair}
        old = _mapping(_resolve(self.base, old_raw))
        new = _mapping(_resolve(self.candidate, new_raw))
        if self.diff_type(path, method, location, old, new):
            return

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                self.add(
                    path, method, field, "response_property_removed", True,
                    f"response property {field} was removed",
                )
            elif name not in old_props:
                self.add(
                    path, method, field, "response_property_added", False,
                    f"response property {field} was added",
                )
            else:
                self.diff_response_schema(
                    path, method, field, old_props[name], new_props[name], seen
                )
        if "items" in old and "items" in new:
            self.diff_response_schema(
                path, method, f"{location}[]", old["items"], new["items"], seen
            )

    # -- schema keywords ---------------------------------------------------

    def diff_type(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping
    ) -> bool:
        """Report a changed ``type``; return whether one was reported."""
        old_type, new_type = old.get("type"), new.get("type")
        if old_type is None or new_type is None or old_type == new_type:
            return False
        self.add(
            path, method, location, "type_changed", True,
            f"type of {location} changed from {old_type!r} to {new_type!r}",
        )
        return True

    def diff_enum(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping
    ) -> None:
        if "enum" not in new:
            return
        new_values = list(new["enum"])
        old_values = old.get("enum")
        if old_values is None or any(value not in new_values for value in old_values):
            self.add(
                path, method, location, "enum_narrowed", True,
                f"enum of {location} narrowed to {new_values!r}",
            )
            return
        added = [value for value in new_values if value not in old_values]
        if added:
            self.add(
                path, method, location, "enum_widened", False,
                f"enum of {location} gained {added!r}",
            )


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None:
        if not ref.startswith("#/"):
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


def _content(document: Mapping, holder: object) -> dict[str, Mapping]:
    """Map each media type of a request body or response to its media object."""
    content = _mapping(_mapping(_resolve(document, holder)).get("content"))
    return {str(media_type): _mapping(media) for media_type, media in content.items()}


def _responses(operation: Mapping) -> dict[str, object]:
    """Map each status code of ``operation``, as a string, to its response."""
    responses = _mapping(operation.get("responses"))
    return {str(status): response for status, response in responses.items()}


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document.
        candidate: The proposed document.

    Returns:
        The changes, sorted by path, method, location and kind, together with
        the ``has_breaking_changes`` gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))

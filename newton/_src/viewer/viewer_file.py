# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
from collections.abc import Hashable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
import warp as wp
from warp._src import types as warp_types

from ..core.types import override
from ..geometry import Gaussian, Mesh
from ..geometry.deformable_visual import DeformableVisualGaussian, DeformableVisualMesh
from ..geometry.materials import MaterialPairProperties
from ..sim import Model, ModelFlags, State
from ..sim.shape_contact_pairs import _ShapeContactPairs
from ..utils.color import ColorSpace
from .viewer import ViewerBase

# Optional CBOR2 support
try:
    import cbor2

    HAS_CBOR2 = True
except ImportError:
    HAS_CBOR2 = False

logger = logging.getLogger(__name__)


T = TypeVar("T")


class RingBuffer(Generic[T]):
    """
    A ring buffer that behaves like a list but only keeps the last N items.

    This class provides a list-like interface while maintaining a fixed capacity.
    When the buffer is full, new items overwrite the oldest items.
    """

    def __init__(self, capacity: int = 100):
        """
        Initialize the ring buffer.

        Args:
            capacity: Maximum number of items to store. Default is 100.
        """
        self.capacity = capacity
        self._buffer: list[T] = []
        self._start = 0  # Index of the oldest item
        self._size = 0  # Current number of items

    def append(self, item: T) -> None:
        """Add an item to the buffer."""
        if self._size < self.capacity:
            # Buffer not full yet, just append
            self._buffer.append(item)
            self._size += 1
        else:
            # Buffer is full, overwrite the oldest item
            self._buffer[self._start] = item
            self._start = (self._start + 1) % self.capacity

    def __len__(self) -> int:
        """Return the number of items in the buffer."""
        return self._size

    def __getitem__(self, index: int) -> T:
        """Get an item by index (0 is the oldest item)."""
        if not isinstance(index, int):
            raise TypeError("Index must be an integer")

        if not (0 <= index < self._size):
            raise IndexError(f"Index {index} out of range [0, {self._size})")

        # Convert logical index to physical buffer index
        if self._size < self.capacity:
            # Buffer not full, simple indexing
            return self._buffer[index]
        else:
            # Buffer is full, need to account for wrap-around
            physical_index = (self._start + index) % self.capacity
            return self._buffer[physical_index]

    def __setitem__(self, index: int, value: T) -> None:
        """Set an item by index."""
        if not isinstance(index, int):
            raise TypeError("Index must be an integer")

        if not (0 <= index < self._size):
            raise IndexError(f"Index {index} out of range [0, {self._size})")

        # Convert logical index to physical buffer index
        if self._size < self.capacity:
            # Buffer not full, simple indexing
            self._buffer[index] = value
        else:
            # Buffer is full, need to account for wrap-around
            physical_index = (self._start + index) % self.capacity
            self._buffer[physical_index] = value

    def __iter__(self):
        """Iterate over items in order (oldest to newest)."""
        for i in range(self._size):
            yield self[i]

    def clear(self) -> None:
        """Clear all items from the buffer."""
        self._buffer.clear()
        self._start = 0
        self._size = 0

    def to_list(self) -> list[T]:
        """Convert the ring buffer to a regular list."""
        return [self[i] for i in range(self._size)]

    def from_list(self, items: list[T]) -> None:
        """Replace buffer contents with items from a list."""
        self.clear()
        for item in items:
            self.append(item)


class ArrayCache(Generic[T]):
    """
    Cache that assigns a monotonically increasing index to each unique key and stores an object with it.

    - Keys are hashable: integers for Warp arrays, meshes and Gaussians, tuples for NumPy arrays.
    - Values are stored alongside the assigned index.
    - During serialization, repeated keys return their existing index; new keys return -1 and are added.
    - During deserialization, lookups happen by index and return the associated object or raise if missing.
    """

    def __init__(self):
        self._key_to_entry: dict[Hashable, tuple[int, T]] = {}
        self._index_to_entry: dict[int, T] = {}
        self._next_index: int = 1

    def try_register_pointer_and_value(self, key: Hashable, value: T) -> int:
        """
        Register an object under a key.

        Args:
            key: Hashable key from one of the module's key helpers
            value: Object to cache

        Returns:
            Existing index if the key already exists; otherwise 0 after inserting a new entry.
        """
        existing_entry = self._key_to_entry.get(key, None)
        if existing_entry is not None:
            existing_index, _ = existing_entry
            return existing_index

        assigned_index = self._next_index
        self._next_index += 1
        self._key_to_entry[key] = (assigned_index, value)
        self._index_to_entry[assigned_index] = value
        return 0

    def try_get_value(self, index: int) -> T:
        """
        Resolve an object by its index.

        Args:
            index: Previously assigned index from try_register_pointer_and_value() or
                  try_register_pointer_and_value_and_index()

        Returns:
            The object associated with the given index.
        """
        return self._index_to_entry[index]

    def try_register_pointer_and_value_and_index(self, key: Hashable, value: T, index: int) -> int:
        """
        Register an object with an explicit, well-defined index (used during deserialization).

        - If the key already exists, the stored index must equal the provided index.
          Returns that index, or raises on mismatch.
        - If the key is new, the provided index must not be used by another entry.
          Adds the mapping and returns the index.
        - Advances the internal next-index counter if necessary.
        """
        existing_entry = self._key_to_entry.get(key, None)
        if existing_entry is not None:
            existing_index, existing_value = existing_entry
            if existing_index != index:
                raise ValueError(
                    f"ArrayCache: key already registered with a different index (have {existing_index}, got {index})"
                )
            return existing_index

        existing_value = self._index_to_entry.get(index, None)
        if existing_value is not None:
            raise ValueError(f"ArrayCache: index {index} already in use for another entry")

        self._key_to_entry[key] = (index, value)
        self._index_to_entry[index] = value
        if index >= self._next_index:
            self._next_index = index + 1
        return index

    def get_index_for_key(self, key: Hashable) -> int:
        """Return the assigned index for an existing key, else raise KeyError."""
        existing_entry = self._key_to_entry.get(key, None)
        if existing_entry is None:
            raise KeyError(f"ArrayCache: key {key} not found")
        return existing_entry[0]

    def clear(self) -> None:
        """Remove all entries and reset the index counter."""
        self._key_to_entry.clear()
        self._index_to_entry.clear()
        self._next_index = 1

    def __len__(self) -> int:
        return len(self._key_to_entry)


def _get_serialization_format(file_path: str) -> str:
    """
    Determine serialization format based on file extension.

    Args:
        file_path: Path to the file

    Returns:
        'json' for .json files, 'cbor2' for .bin files

    Raises:
        ValueError: If file extension is not supported
    """
    _, ext = os.path.splitext(file_path.lower())
    if ext == ".json":
        return "json"
    elif ext == ".bin":
        if not HAS_CBOR2:
            raise ImportError("cbor2 library is required for .bin files. Install with: pip install 'cbor2>=5.7.0'")
        return "cbor2"
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Supported extensions: .json, .bin")


def _ptr_key_from_numpy(arr: np.ndarray) -> int:
    # The underlying buffer address is a stable key part within a process. A view
    # starts at an address inside its base buffer; _np_key adds the shape and dtype
    # so a view that starts at another array's address gets its own entry.
    # Empty arrays share a null data buffer, so distinct empties would otherwise
    # collide on the same key; fall back to object identity for them.
    if arr.size == 0:
        return id(arr)
    return int(arr.__array_interface__["data"][0])


_NP_TAG = 1 << 60
_WARP_TAG = 2 << 60
_MESH_TAG = 3 << 60
_GAUSSIAN_TAG = 4 << 60
_GAUSSIAN_RECORD_FIELDS = (
    "positions",
    "rotations",
    "scales",
    "opacities",
    "sh_coeffs",
    "sh_degree",
    "sh_color_space",
    "min_response",
    "sorting_mode",
)


def _np_key(arr: np.ndarray) -> tuple[int, int, tuple[int, ...], str]:
    # A view can start at another array's address (a Gaussian keeps views of the arrays it is
    # built from), so the shape and dtype are part of the key: equal address, shape and dtype
    # of contiguous arrays means the same data.
    return (_NP_TAG, _ptr_key_from_numpy(arr), arr.shape, arr.dtype.str)


def _warp_key(x) -> int:
    try:
        base = int(x.ptr)
    except Exception:
        base = int(id(x))
    return _WARP_TAG + base


def _mesh_key_from_object(mesh: Mesh) -> int:
    return _MESH_TAG + int(id(mesh))


def _gaussian_key_from_object(gaussian: Gaussian) -> int:
    return _GAUSSIAN_TAG + int(id(gaussian))


def serialize_ndarray(arr: np.ndarray, format_type: str = "json", cache: ArrayCache | None = None) -> dict:
    """
    Serialize a numpy ndarray to a dictionary representation.

    Args:
        arr: The numpy array to serialize.
        format_type: The serialization format ('json' or 'cbor2').

    Returns:
        A dictionary containing the array's type, dtype, shape, and data.
    """
    if format_type == "json":
        return {
            "__type__": "numpy.ndarray",
            "dtype": str(arr.dtype),
            "shape": arr.shape,
            "data": json.dumps(arr.tolist()),
        }
    elif format_type == "cbor2":
        try:
            arr_c = np.ascontiguousarray(arr)
            # Required check to test if tobytes will work without using pickle internally
            # arr.view will throw an exception if the dtype is not supported
            arr.view(dtype=np.float32)
            if cache is None:
                return {
                    "__type__": "numpy.ndarray",
                    "dtype": arr.dtype.str,
                    "shape": arr.shape,
                    "order": "C",
                    "binary_data": arr_c.tobytes(order="C"),
                }
            # Cache-aware: assign or reuse an index
            key = _np_key(arr_c)
            idx = cache.try_register_pointer_and_value(key, arr_c)
            if idx == 0:
                # First occurrence: write full payload with index
                assigned = cache.get_index_for_key(key)
                return {
                    "__type__": "numpy.ndarray",
                    "dtype": arr_c.dtype.str,
                    "shape": arr_c.shape,
                    "order": "C",
                    "binary_data": arr_c.tobytes(order="C"),
                    "cache_index": int(assigned),
                }
            else:
                # Reference only
                return {
                    "__type__": "numpy.ndarray_ref",
                    "cache_index": int(idx),
                    "dtype": arr_c.dtype.str,
                    "shape": arr_c.shape,
                    "order": "C",
                }
        except (ValueError, TypeError):
            # Fallback to list serialization for dtypes that can't be serialized as binary
            return {
                "__type__": "numpy.ndarray",
                "dtype": str(arr.dtype),
                "shape": arr.shape,
                "data": arr.tolist(),
                "is_binary": False,
            }
    else:
        raise ValueError(f"Unsupported format_type: {format_type}")


def deserialize_ndarray(
    data: Mapping[str, Any], format_type: str = "json", cache: ArrayCache | None = None
) -> np.ndarray:
    """
    Deserialize a mapping representation back to a numpy ndarray.

    Args:
        data: Mapping-like decoded serialized array data.
        format_type: The serialization format ('json' or 'cbor2').

    Returns:
        The reconstructed numpy array.
    """
    if data.get("__type__") == "numpy.ndarray_ref":
        if cache is None:
            raise ValueError("ArrayCache is required to resolve numpy.ndarray_ref")
        ref_index = int(data["cache_index"])
        # Try to resolve immediately; if not yet registered (forward ref), defer
        try:
            return cache.try_get_value(ref_index)
        except KeyError:
            return {"__cache_ref__": {"index": ref_index, "kind": "numpy"}}

    if data.get("__type__") != "numpy.ndarray":
        raise ValueError("Invalid data format for numpy array deserialization")

    dtype = np.dtype(data["dtype"])
    shape = tuple(data["shape"])

    if format_type == "json":
        array_data = json.loads(data["data"])
        return np.array(array_data, dtype=dtype).reshape(shape)
    elif format_type == "cbor2":
        if "binary_data" in data:
            binary = data["binary_data"]
            order = data.get("order", "C")
            arr = np.frombuffer(binary, dtype=dtype)
            arr = arr.reshape(shape, order=order)
            # Register in cache if available and index provided
            if cache is not None and "cache_index" in data:
                # The loaded array's own address, shape and dtype serve as its key; each full
                # array is unique in the stream, and references resolve by index.
                key = _np_key(arr)
                cache.try_register_pointer_and_value_and_index(key, arr, int(data["cache_index"]))
            return arr
        else:
            # Fallback to list deserialization for non-binary data
            array_data = data["data"]
            return np.array(array_data, dtype=dtype).reshape(shape)
    else:
        raise ValueError(f"Unsupported format_type: {format_type}")


def serialize(obj, callback, _visited=None, _path="", format_type="json", cache: ArrayCache | None = None):
    """
    Recursively serialize an object into a dict, handling primitives,
    containers, and custom class instances. Calls callback(obj) for every object
    and replaces obj with the callback's return value before continuing.

    Args:
        obj: The object to serialize.
        callback: A function taking two arguments (the object and current path) and returning the (possibly transformed) object.
        _visited: Internal set to avoid infinite recursion from circular references.
        _path: Internal parameter tracking the current path/member name.
        format_type: The serialization format ('json' or 'cbor2').
    """
    if _visited is None:
        _visited = set()

    # Run through callback first (object may be replaced)
    result = callback(obj, _path)
    if result is not obj:
        return result

    obj_id = id(obj)
    if obj_id in _visited:
        return "<circular_reference>"

    # Add to visited set (stack-like behavior)
    _visited.add(obj_id)

    try:
        # Primitive types
        if isinstance(obj, str | int | float | bool | type(None)):
            return {"__type__": type(obj).__name__, "value": obj}

        # NumPy scalar types
        if isinstance(obj, np.number):
            # Normalize to "numpy.<typename>" for compatibility with deserializer
            return {
                "__type__": f"numpy.{type(obj).__name__}",
                "value": obj.item(),  # Convert numpy scalar to Python scalar
            }

        # NumPy arrays
        if isinstance(obj, np.ndarray):
            return serialize_ndarray(obj, format_type, cache)

        # Mappings (like dict)
        if isinstance(obj, Mapping):
            return {
                "__type__": type(obj).__name__,
                "items": {
                    str(k): serialize(
                        v, callback, _visited, f"{_path}.{k}" if _path else str(k), format_type, cache=cache
                    )
                    for k, v in obj.items()
                },
            }

        # Iterables (like list, tuple, set)
        if isinstance(obj, Iterable) and not isinstance(obj, str | bytes | bytearray):
            type_name = "set" if isinstance(obj, AbstractSet) else type(obj).__name__
            return {
                "__type__": type_name,
                "items": [
                    serialize(
                        item, callback, _visited, f"{_path}[{i}]" if _path else f"[{i}]", format_type, cache=cache
                    )
                    for i, item in enumerate(obj)
                ],
            }

        # Custom object — serialize attributes
        if hasattr(obj, "__dict__"):
            attributes = vars(obj)
            if isinstance(obj, DeformableVisualMesh):
                # Read-only attributes are stored under private names; keep the public ones in the file.
                attributes = {name.removeprefix("_"): value for name, value in attributes.items()}
            if isinstance(obj, Model):
                attributes = dict(attributes)
                attributes["shape_contact_pairs"] = attributes.pop("_shape_contact_pairs", None)
                pair_count = attributes.pop("_shape_contact_pair_count", None)
                if pair_count is not None:
                    attributes["shape_contact_pair_count"] = pair_count
                attributes.pop("_shape_contact_pair_counts", None)
                table = attributes.pop("_material_pair_table")
                attributes.pop("_material_pair_columns")
                attributes["material_pair_data"] = None
                if table.values is not None:
                    # Record named scalar arrays because the generic recorder skips Warp struct arrays.
                    values = table.values.numpy()
                    attributes["material_pair_data"] = {
                        "keys": table.keys.numpy(),
                        "values": {name: values[name] for name in values.dtype.names},
                    }
                # Keep the public name in the file; the skinning batches are derived from the
                # meshes and rebuilt on demand.
                attributes["deformable_visual_meshes"] = attributes.pop("_deformable_visual_meshes", ())
                attributes["deformable_visual_mesh_count"] = len(attributes["deformable_visual_meshes"])
                attributes.pop("_deformable_visual_skin_batches", None)
                attributes.pop("_deformable_visual_gaussian_batch", None)
            elif isinstance(obj, Model.AttributeNamespace):
                # Runtime compatibility hooks are not model state; record the canonical arrays instead.
                attributes = {name: value for name, value in attributes.items() if name != "_deprecated_aliases"}
            return {
                "__type__": obj.__class__.__name__,
                "__module__": obj.__class__.__module__,
                "attributes": {
                    attr: serialize(
                        value, callback, _visited, f"{_path}.{attr}" if _path else attr, format_type, cache=cache
                    )
                    for attr, value in attributes.items()
                },
            }

        # Fallback — non-serializable type
        raise ValueError(f"Cannot serialize object of type {type(obj)}")
    finally:
        # Remove from visited set when done (stack-like cleanup)
        _visited.discard(obj_id)


def _is_struct_dtype(dtype) -> bool:
    """Check if a warp dtype is a struct type (decorated with @wp.struct)."""
    return type(dtype).__name__ == "Struct"


def _serialize_warp_dtype(dtype) -> dict:
    """
    Serialize a warp dtype with full metadata for proper reconstruction.

    For built-in types (vec3f, mat33f, etc.), just stores the type string.
    For dynamically created types (vec_t, mat_t), also stores length/shape
    and scalar type metadata to enable reconstruction.

    Args:
        dtype: The warp dtype to serialize.

    Returns:
        A dict containing dtype info that can be used to reconstruct the type.
    """
    dtype_str = str(dtype)
    dtype_name = dtype.__name__

    result = {"__dtype__": dtype_str}

    # Check if this is a dynamically created type that needs extra metadata
    if dtype_name in ("vec_t", "mat_t", "quat_t"):
        # Get scalar type
        try:
            scalar_type = warp_types.type_scalar_type(dtype)
            result["__scalar_type__"] = scalar_type.__name__
        except Exception:
            pass

        # Get length/shape
        try:
            length = warp_types.type_length(dtype)
            result["__type_length__"] = length
        except Exception:
            pass

        # For matrices, also get shape
        if hasattr(dtype, "_shape_"):
            result["__type_shape__"] = list(dtype._shape_)

    return result


_MODEL_BVH_RECORDING_DEFAULTS = {
    "bvh_shapes": None,
    "bvh_shapes_group_roots": None,
    "bvh_shape_enabled": None,
    "bvh_shape_count_enabled": 0,
    "bvh_shape_bounds": None,
    "bvh_shape_world_transforms": None,
    "bvh_particles": None,
    "bvh_particles_group_roots": None,
    "_gaussians": None,
    "_gaussian_bvhs": None,
}


def pointer_as_key(obj, format_type: str = "json", cache: ArrayCache | None = None):
    def callback(x, path):
        if path.startswith("model."):
            model_attr = path.removeprefix("model.").partition(".")[0]
            if model_attr in _MODEL_BVH_RECORDING_DEFAULTS:
                return _MODEL_BVH_RECORDING_DEFAULTS[model_attr]

        if isinstance(x, wp.array):
            # Skip arrays with struct dtypes - they can't be serialized
            if _is_struct_dtype(x.dtype):
                return None
            # Get dtype info with metadata for dynamic types
            dtype_info = _serialize_warp_dtype(x.dtype)
            # Use device pointer as cache key
            if cache is not None:
                key = _warp_key(x)
                idx = cache.try_register_pointer_and_value(key, x)
                if idx > 0:
                    return {
                        "__type__": "warp.array_ref",
                        **dtype_info,
                        "cache_index": int(idx),
                    }
                # First occurrence: store full payload plus cache_index
                assigned = cache.get_index_for_key(key)
                return {
                    "__type__": "warp.array",
                    **dtype_info,
                    "cache_index": int(assigned),
                    # Avoid nested cache for raw bytes to keep warp-level dedup authoritative
                    "data": serialize_ndarray(x.numpy(), format_type, cache=None),
                }
            # No cache: fall back to plain encoding
            return {
                "__type__": "warp.array",
                **dtype_info,
                "data": serialize_ndarray(x.numpy(), format_type, cache=None),
            }

        if isinstance(x, wp.HashGrid):
            return {"__type__": "warp.HashGrid", "data": None}

        if isinstance(x, wp.Bvh):
            return {"__type__": "warp.Bvh", "data": None}

        if isinstance(x, wp.Mesh):
            return {"__type__": "warp.Mesh", "data": None}

        if isinstance(x, Gaussian):
            # Save the appearance, not the process-local device buffers or BVH handles, and an
            # asset shared by several shapes once, like a Mesh.
            if cache is not None:
                gaussian_key = _gaussian_key_from_object(x)
                idx = cache.try_register_pointer_and_value(gaussian_key, x)
                if idx > 0:
                    return {"__type__": "newton.geometry.Gaussian_ref", "cache_index": int(idx)}
            record = {
                "__type__": "newton.geometry.Gaussian",
                "data": {
                    name: serialize(getattr(x, name), callback, format_type=format_type, cache=cache)
                    for name in _GAUSSIAN_RECORD_FIELDS
                },
            }
            if cache is not None:
                record["cache_index"] = int(cache.get_index_for_key(gaussian_key))
            return record

        if isinstance(x, Mesh):
            # Use vertices buffer address as mesh key
            mesh_data = {
                "vertices": serialize_ndarray(x.vertices, format_type, cache),
                "indices": serialize_ndarray(x.indices, format_type, cache),
                "is_solid": x.is_solid,
                "has_inertia": x.has_inertia,
                "maxhullvert": x.maxhullvert,
                "color": None if x.color is None else [float(x.color[0]), float(x.color[1]), float(x.color[2])],
                "opacity": x.opacity,
                "mass": x.mass,
                "com": [float(x.com[0]), float(x.com[1]), float(x.com[2])],
                "inertia": serialize_ndarray(np.array(x.inertia), format_type, cache),
            }
            if cache is not None:
                mesh_key = _mesh_key_from_object(x)
                idx = cache.try_register_pointer_and_value(mesh_key, x)
                if idx > 0:
                    return {"__type__": "newton.geometry.Mesh_ref", "cache_index": int(idx)}
                assigned = cache.get_index_for_key(mesh_key)
                return {"__type__": "newton.geometry.Mesh", "cache_index": int(assigned), "data": mesh_data}
            return {"__type__": "newton.geometry.Mesh", "data": mesh_data}

        if isinstance(x, wp.Device):
            return {"__type__": "wp.Device", "data": None}

        if callable(x):
            return {"__type__": "callable", "data": None}

        return x

    return serialize(obj, callback, format_type=format_type, cache=cache)


_MISSING = object()


def _check_recorded_visual_meshes(source_dict: Mapping[str, Any], model: Model) -> None:
    """Raise if a recording's visual meshes or their driver layout differ from a finalized model's.

    A recording without visual meshes, whether it predates them or recorded a model that had
    none, only has to match the element counts the kept meshes are bound to.
    """
    recorded = source_dict.get("deformable_visual_meshes")
    current = model.deformable_visual_meshes
    same_meshes = not recorded or (
        len(current) == len(recorded)
        and all(a.kind == b.kind and a.vertex_count == b.vertex_count for a, b in zip(current, recorded, strict=True))
    )
    same_drivers = all(
        source_dict.get(name, getattr(model, name)) == getattr(model, name)
        for name in ("particle_count", "body_count", "tri_count", "tet_count")
    )
    if not (same_meshes and same_drivers):
        raise ValueError(
            f"The recording does not match the {len(current)} deformable visual meshes of the finalized model or "
            "the particle, body, triangle and tetrahedron counts they are bound to; load it into a model without "
            "visual meshes"
        )


def transfer_to_model(source_dict: Mapping[str, Any], target_obj, post_load_init_callback=None, _path=""):
    """
    Recursively transfer values from ``source_dict`` into ``target_obj``.

    The walk is source-driven: each non-private key in ``source_dict`` is matched against
    the corresponding slot on ``target_obj``. Source keys not declared on ``target_obj``
    are dropped, with one exception — ``Model.AttributeNamespace`` targets hold arbitrary
    user-defined keys, so a namespace target accepts every source key. When the source
    carries a ``Model.AttributeNamespace`` (reconstructed by :func:`deserialize`) that the
    target lacks, it is installed wholesale so namespaces like ``model.mujoco`` roundtrip.
    Model collision-edge storage also accepts private keys and their legacy public names.

    Args:
        source_dict: Mapping-like decoded values to transfer from deserialization.
        target_obj: Target object to receive the values.
        post_load_init_callback: Optional function taking (target_obj, path) called after
            all children are processed.
        _path: Internal parameter tracking the current path.
    """
    if not hasattr(target_obj, "__dict__"):
        return
    if not isinstance(source_dict, Mapping):
        return

    target_is_namespace = isinstance(target_obj, Model.AttributeNamespace)
    target_is_model = isinstance(target_obj, Model)

    if target_is_model and target_obj.deformable_visual_meshes:
        # Visual meshes are fixed once set, so a finalized model keeps its own; the recording
        # must then describe the same meshes over the same particle and body layout. Check
        # this before anything is copied, so a mismatch leaves the model untouched.
        _check_recorded_visual_meshes(source_dict, target_obj)

    for attr_name, source_value in source_dict.items():
        if target_is_model and attr_name == "material_names":
            # Shape material IDs and pair keys refer to this recorded registry.
            target_obj.material_names = tuple(source_value)
            continue

        if target_is_model and attr_name in {
            "_shape_collision_filter_pairs",
            "shape_collision_filter_pairs",
        }:
            target_obj._set_shape_collision_filter_pairs(source_value)  # pyright: ignore[reportPrivateUsage]
            continue

        if target_is_model and attr_name in {
            "shape_contact_pairs",
            "_shape_contact_pairs",
            "shape_contact_pair_count",
            "_shape_contact_pair_count",
        }:
            continue

        if target_is_model and attr_name == "deformable_visual_meshes":
            # Only a model without visual meshes takes the recorded ones; skinning batches
            # derived earlier, for example by finalizing an empty builder, are dropped. A
            # finalized model keeps its own, checked above.
            if not target_obj.deformable_visual_meshes:
                target_obj._deformable_visual_meshes = tuple(source_value)
                target_obj._deformable_visual_skin_batches = None
            continue

        if target_is_model and attr_name == "deformable_visual_mesh_count":
            continue  # derived from the meshes the model ends up with

        if target_is_model and attr_name.removeprefix("_") in {
            "mesh_edge_indices",
            "mesh_edge_centers",
            "mesh_edge_halves",
            "shape_edge_range",
        }:
            setattr(target_obj, f"_{attr_name.removeprefix('_')}", source_value)
            continue

        if attr_name.startswith("_"):
            continue

        if (
            target_is_model
            and attr_name == "shape_source_ptr"
            and isinstance(source_value, wp.array)
            and source_value.dtype is wp.uint64
        ):
            # Older recordings stored geometry source IDs in wp.uint64 arrays.
            target_obj.shape_source_ptr = source_value.view(wp.handle)
            continue

        target_value = getattr(target_obj, attr_name, _MISSING)

        # Source carries a reconstructed AttributeNamespace (e.g. ``model.mujoco``).
        # Install it on the target only when the slot is empty; if the target already has
        # a namespace there, merge attrs into it; otherwise skip rather than overwrite a
        # non-namespace target.
        if isinstance(source_value, Model.AttributeNamespace):
            if target_value is _MISSING:
                try:
                    setattr(target_obj, attr_name, source_value)
                except (AttributeError, TypeError):
                    pass
            elif isinstance(target_value, Model.AttributeNamespace):
                for ns_attr, ns_value in vars(source_value).items():
                    if ns_attr.startswith("_"):
                        continue
                    setattr(target_value, ns_attr, ns_value)
            continue

        # Recurse into sub-objects (custom objects with a __dict__) when source is a dict.
        if isinstance(source_value, Mapping) and target_value is not _MISSING and hasattr(target_value, "__dict__"):
            current_path = f"{_path}.{attr_name}" if _path else attr_name
            transfer_to_model(source_value, target_value, post_load_init_callback, current_path)
            continue

        # Drop source keys not declared on the target. AttributeNamespace targets hold
        # arbitrary user-defined keys by design, so they bypass this guard.
        if target_value is _MISSING and not target_is_namespace:
            continue

        # Length-match guard for Python sequences: refuse to overwrite a populated target
        # list/array with a mismatched-length source list.
        if isinstance(source_value, list | tuple) and target_value is not _MISSING and hasattr(target_value, "__len__"):
            try:
                target_len = len(target_value)
            except TypeError:
                target_len = None
            if target_len is not None and target_len != 0 and target_len != len(source_value):
                continue

        try:
            setattr(target_obj, attr_name, source_value)
        except (AttributeError, TypeError):
            pass

    if target_is_model:
        if "material_pair_data" in source_dict:
            material_pairs = source_dict["material_pair_data"]
            if material_pairs is None:
                target_obj._set_material_pair_table([], None)
            else:
                fields = material_pairs["values"]
                values = np.empty(fields["mu"].shape, dtype=MaterialPairProperties.numpy_dtype())
                for name in values.dtype.names:
                    values[name] = fields[name]
                target_obj._set_material_pair_table(material_pairs["keys"], values)

        # Restore pair storage and topology; the count is derived from their contents.
        pairs = source_dict.get("shape_contact_pairs", source_dict.get("_shape_contact_pairs", _MISSING))
        if pairs is not _MISSING:
            target_obj.shape_contact_pairs = pairs
        data = source_dict.get("_shape_contact_pair_data")
        if isinstance(data, Mapping):
            target_obj._shape_contact_pair_data = _ShapeContactPairs(  # pyright: ignore[reportPrivateUsage]
                data["shape_body"],
                data["shape_world"],
                data["shape_group"],
                data["shape_flags"],
                data["filter_pairs"],
                data["world_count"],
            )
            target_obj._shape_contact_pair_count = int(target_obj._shape_contact_pair_data.counts.sum())  # pyright: ignore[reportPrivateUsage]

    if post_load_init_callback is not None:
        post_load_init_callback(target_obj, _path)


def deserialize(data, callback, _path="", format_type="json", cache: ArrayCache | None = None):
    """
    Recursively deserialize mapping-like data back into objects, handling primitives,
    containers, and custom class instances. Calls callback(obj, path) for every object
    and replaces obj with the callback's return value before continuing.

    Args:
        data: The serialized data to deserialize.
        callback: A function taking two arguments (the decoded data and current path) and returning the
            (possibly transformed) object.
        _path: Internal parameter tracking the current path/member name.
        format_type: The serialization format ('json' or 'cbor2').
    """
    # Run through callback first (object may be replaced)
    result = callback(data, _path)
    if result is not data:
        return result

    # If not mapping-like with __type__, return as-is
    if not isinstance(data, Mapping) or "__type__" not in data:
        return data

    type_name = data["__type__"]

    # Primitive types
    if type_name in ("str", "int", "float", "bool", "NoneType"):
        return data["value"]

    # NumPy scalar types
    if type_name.startswith("numpy."):
        if type_name in ("numpy.ndarray", "numpy.ndarray_ref"):
            return deserialize_ndarray(data, format_type, cache)

        scalar_name = type_name.removeprefix("numpy.")
        numpy_type = getattr(np, scalar_name, None)
        try:
            is_number_type = (
                isinstance(numpy_type, type)
                and issubclass(numpy_type, np.number)
                and np.dtype(numpy_type).type is numpy_type
                and numpy_type.__name__ == scalar_name
            )
        except TypeError:
            is_number_type = False
        if not is_number_type:
            raise ValueError(f"Unsupported NumPy scalar type: {type_name}")
        assert isinstance(numpy_type, type)
        return numpy_type(data["value"])

    # Mappings (like dict)
    if type_name == "dict":
        return {
            k: deserialize(v, callback, f"{_path}.{k}" if _path else k, format_type, cache)
            for k, v in data["items"].items()
        }

    # Iterables (like list, tuple, set)
    if type_name in ("list", "tuple", "set"):
        items = [
            deserialize(item, callback, f"{_path}[{i}]" if _path else f"[{i}]", format_type, cache)
            for i, item in enumerate(data["items"])
        ]
        if type_name == "tuple":
            return tuple(items)
        elif type_name == "set":
            return set(items)
        else:
            return items

    # Custom objects
    if "attributes" in data:
        if type_name == "Gaussian" and data.get("__module__") == Gaussian.__module__:
            attributes = {
                attr: deserialize(value, callback, f"{_path}.{attr}", format_type, cache)
                for attr, value in data["attributes"].items()
            }
            return Gaussian(
                sh_color_space=attributes.get("sh_color_space", ColorSpace.SRGB),
                **{
                    name: attributes.get(name, attributes.get(f"_{name}"))
                    for name in (
                        "positions",
                        "rotations",
                        "scales",
                        "opacities",
                        "sh_coeffs",
                        "sh_degree",
                        "min_response",
                        "sorting_mode",
                    )
                },
            )

        if type_name == "DeformableVisualGaussian" and data.get("__module__") == DeformableVisualGaussian.__module__:
            attributes = {
                attr: deserialize(value, callback, f"{_path}.{attr}", format_type, cache)
                for attr, value in data["attributes"].items()
            }
            visual = DeformableVisualGaussian(
                kind=attributes.get("kind", DeformableVisualMesh.Kind.TETRAHEDRON),
                **{
                    name: attributes[name]
                    for name in (
                        "gaussian",
                        "parent",
                        "weights",
                        "rest_rotations",
                        "rest_scales",
                        "shape",
                        "world",
                        "label",
                        "index",
                        "body_path",
                        "sim_path",
                        "graphics_path",
                    )
                },
            )
            visual._bind_poses = attributes.get("_bind_poses")
            visual._bind_offsets = attributes.get("_bind_offsets")
            return visual

        if type_name == "AttributeSpec" and data.get("__module__") == Model.AttributeSpec.__module__:
            attributes = {
                attr: deserialize(value, callback, f"{_path}.{attr}" if _path else attr, format_type, cache)
                for attr, value in data["attributes"].items()
            }
            for attr in ("frequency", "references"):
                if isinstance(attributes.get(attr), int):
                    attributes[attr] = Model.AttributeFrequency(attributes[attr])
            if isinstance(attributes.get("assignment"), int):
                attributes["assignment"] = Model.AttributeAssignment(attributes["assignment"])
            return Model.AttributeSpec(**attributes)

        # Reconstruct AttributeNamespace as a real instance so downstream consumers
        # (notably ``transfer_to_model``) can identify it without resorting to a
        # heuristic on serialized field names.
        if type_name == "AttributeNamespace":
            attrs_data = data["attributes"]
            name_data = attrs_data.get("_name")
            ns_name = (
                deserialize(name_data, callback, f"{_path}._name" if _path else "_name", format_type, cache)
                if name_data is not None
                else ""
            )
            ns = Model.AttributeNamespace(ns_name)
            for attr, value in attrs_data.items():
                if attr == "_name":
                    continue
                setattr(
                    ns,
                    attr,
                    deserialize(value, callback, f"{_path}.{attr}" if _path else attr, format_type, cache),
                )
            return ns

        if type_name == "DeformableVisualMesh" and data.get("__module__") == DeformableVisualMesh.__module__:
            attributes = {
                attr: deserialize(value, callback, f"{_path}.{attr}" if _path else attr, format_type, cache)
                for attr, value in data["attributes"].items()
            }
            mesh = DeformableVisualMesh(
                kind=attributes["kind"],
                rest_vertices=attributes["rest_vertices"],
                indices=attributes["indices"],
                parent=attributes["parent"],
                weights=attributes.get("weights"),
                local_offsets=attributes.get("local_offsets"),
                uvs=attributes.get("uvs"),
                texture=attributes.get("texture"),
                world=attributes.get("world", -1),
                label=attributes.get("label", ""),
                index=attributes.get("index", -1),
            )
            for name in ("body_path", "sim_path", "graphics_path"):
                setattr(mesh, f"_{name}", attributes.get(name))
            return mesh

        # Fallback: return a flat dict of decoded attributes for other custom classes.
        return {
            attr: deserialize(value, callback, f"{_path}.{attr}" if _path else attr, format_type, cache)
            for attr, value in data["attributes"].items()
        }

    # Unknown type - return the data as-is
    return data["value"] if isinstance(data, Mapping) and "value" in data else data


def extract_last_type_name(class_str: str) -> str:
    """
    Extracts the last type name from a string like:
    "<class 'warp.types.uint64'>" -> "uint64"
    """
    if class_str.startswith("<class '") and class_str.endswith("'>"):
        inner = class_str[len("<class '") : -len("'>")]
        return inner.split(".")[-1]
    raise ValueError(f"Unexpected format: {class_str}")


# Mapping of scalar type names to warp scalar types and suffixes
_SCALAR_TYPE_MAP = {
    "float32": (wp.float32, "f"),
    "float64": (wp.float64, "d"),
    "int32": (wp.int32, "i"),
    "int64": (wp.int64, "l"),
    "uint32": (wp.uint32, "u"),
    "uint64": (wp.uint64, "ul"),
    "int16": (wp.int16, "h"),
    "uint16": (wp.uint16, "uh"),
    "int8": (wp.int8, "b"),
    "uint8": (wp.uint8, "ub"),
}

# Mapping numpy dtypes to warp scalar suffixes
_NUMPY_DTYPE_TO_SUFFIX = {
    np.float32: "f",
    np.float64: "d",
    np.int32: "i",
    np.int64: "l",
    np.uint32: "u",
    np.uint64: "ul",
}

# Mapping numpy dtypes to warp scalar types (for dynamic type creation)
_NUMPY_TO_WARP_SCALAR = {
    np.float32: wp.float32,
    np.float64: wp.float64,
    np.int32: wp.int32,
    np.int64: wp.int64,
    np.uint32: wp.uint32,
    np.uint64: wp.uint64,
    np.int16: wp.int16,
    np.uint16: wp.uint16,
    np.int8: wp.int8,
    np.uint8: wp.uint8,
}


def _resolve_warp_dtype(
    dtype_str: str,
    serialized_data: Mapping[str, Any] | None = None,
    np_arr: np.ndarray | None = None,
):
    """
    Resolve a dtype string to a warp dtype, with backwards compatibility.

    Uses metadata from serialized_data when available (for new recordings),
    falls back to inferring from numpy array shape (for old recordings).

    Args:
        dtype_str: The dtype name extracted from serialized data.
        serialized_data: Optional mapping containing dtype metadata (__scalar_type__, __type_length__, __type_shape__).
        np_arr: Optional numpy array to infer shape for generic types (fallback for old recordings).

    Returns:
        The warp dtype object.

    Raises:
        AttributeError: If the dtype cannot be resolved.
    """
    # Try direct lookup first
    if hasattr(wp, dtype_str):
        return getattr(wp, dtype_str)

    # Try to reconstruct from metadata (new recordings)
    if serialized_data is not None:
        scalar_type_name = serialized_data.get("__scalar_type__")
        type_length = serialized_data.get("__type_length__")
        type_shape = serialized_data.get("__type_shape__")

        if scalar_type_name and scalar_type_name in _SCALAR_TYPE_MAP:
            scalar_type, suffix = _SCALAR_TYPE_MAP[scalar_type_name]

            # Handle vector types (vec_t)
            if dtype_str == "vec_t" and type_length:
                inferred = f"vec{type_length}{suffix}"
                if hasattr(wp, inferred):
                    return getattr(wp, inferred)
                # For non-standard lengths, create dynamically
                return wp.types.vector(type_length, scalar_type)

            # Handle matrix types (mat_t)
            if dtype_str == "mat_t" and type_shape and len(type_shape) == 2:
                rows, cols = type_shape
                inferred = f"mat{rows}{cols}{suffix}"
                if hasattr(wp, inferred):
                    return getattr(wp, inferred)
                # For non-standard shapes, create dynamically
                return wp.types.matrix((rows, cols), scalar_type)

            # Handle quaternion types (quat_t)
            if dtype_str == "quat_t":
                inferred = f"quat{suffix}"
                if hasattr(wp, inferred):
                    return getattr(wp, inferred)

    # Fallback: infer from numpy array shape (for old recordings without metadata)
    if dtype_str == "vec_t" and np_arr is not None and np_arr.ndim >= 1:
        vec_len = np_arr.shape[-1] if np_arr.ndim > 1 else np_arr.shape[0]
        suffix = _NUMPY_DTYPE_TO_SUFFIX.get(np_arr.dtype.type, "f")
        inferred = f"vec{vec_len}{suffix}"
        if hasattr(wp, inferred):
            logger.info("[Recorder] Inferred dtype '%s' from data shape for generic 'vec_t'", inferred)
            return getattr(wp, inferred)
        # For non-standard vector lengths (e.g., vec5), create dynamically
        scalar_type = _NUMPY_TO_WARP_SCALAR.get(np_arr.dtype.type, wp.float32)
        logger.info("[Recorder] Creating dynamic vector type vec%s with %s", vec_len, scalar_type.__name__)
        return wp.types.vector(vec_len, scalar_type)

    if dtype_str == "mat_t" and np_arr is not None and np_arr.ndim >= 2:
        rows = np_arr.shape[-2] if np_arr.ndim > 2 else np_arr.shape[0]
        cols = np_arr.shape[-1]
        suffix = _NUMPY_DTYPE_TO_SUFFIX.get(np_arr.dtype.type, "f")
        inferred = f"mat{rows}{cols}{suffix}"
        if hasattr(wp, inferred):
            logger.info("[Recorder] Inferred dtype '%s' from data shape for generic 'mat_t'", inferred)
            return getattr(wp, inferred)
        # For non-standard matrix shapes, create dynamically
        scalar_type = _NUMPY_TO_WARP_SCALAR.get(np_arr.dtype.type, wp.float32)
        logger.info("[Recorder] Creating dynamic matrix type mat%sx%s with %s", rows, cols, scalar_type.__name__)
        return wp.types.matrix((rows, cols), scalar_type)

    # If dtype ends with 'f' or 'd', try without suffix (e.g., vec3f -> vec3)
    if dtype_str.endswith("f") or dtype_str.endswith("d"):
        base = dtype_str[:-1]
        if hasattr(wp, base):
            return getattr(wp, base)

    raise AttributeError(f"Cannot resolve warp dtype: '{dtype_str}'")


# returns a model and a state history
def depointer_as_key(data: Mapping[str, Any], format_type: str = "json", cache: ArrayCache | None = None):
    """
    Deserialize Newton simulation data using callback approach.

    Args:
        data: Mapping-like serialized data containing model and states.
        format_type: The serialization format ('json' or 'cbor2').

    Returns:
        The deserialized data structure.
    """

    def callback(x, path):
        # Optimization: extract type once to avoid repeated isinstance and dict lookups
        x_type = x.get("__type__") if isinstance(x, Mapping) else None

        if x_type == "warp.array_ref":
            if cache is None:
                raise ValueError("ArrayCache required to resolve warp.array_ref")
            ref_index = int(x["cache_index"])
            try:
                return cache.try_get_value(ref_index)
            except KeyError:
                return {"__cache_ref__": {"index": ref_index, "kind": "warp.array"}}

        elif x_type == "warp.array":
            try:
                dtype_str = extract_last_type_name(x["__dtype__"])
                np_arr = deserialize_ndarray(x["data"], format_type, cache)
                # Pass the full serialized dict for metadata, and np_arr as fallback for old recordings
                a = _resolve_warp_dtype(dtype_str, serialized_data=x, np_arr=np_arr)
                result = wp.array(np_arr, dtype=a)
                # Register in cache if provided index present (optimization: single dict lookup)
                cache_index = x.get("cache_index")
                if cache is not None and cache_index is not None:
                    key = _warp_key(result)
                    cache.try_register_pointer_and_value_and_index(key, result, int(cache_index))
                return result
            except Exception as e:
                logger.warning("[Recorder] Failed to deserialize warp.array at '%s': %s", path, e)
                return None

        elif x_type == "warp.HashGrid":
            # Return None or create empty HashGrid as appropriate
            return None

        elif x_type == "warp.Bvh":
            return None

        elif x_type == "warp.Mesh":
            # Return None or create empty Mesh as appropriate
            return None

        elif x_type == "newton.geometry.Mesh_ref":
            if cache is None:
                raise ValueError("ArrayCache required to resolve Mesh_ref")
            ref_index = int(x["cache_index"])
            try:
                return cache.try_get_value(ref_index)
            except KeyError:
                return {"__cache_ref__": {"index": ref_index, "kind": "mesh"}}

        elif x_type == "newton.geometry.Gaussian_ref":
            if cache is None:
                raise ValueError("ArrayCache required to resolve Gaussian_ref")
            ref_index = int(x["cache_index"])
            try:
                return cache.try_get_value(ref_index)
            except KeyError:
                return {"__cache_ref__": {"index": ref_index, "kind": "gaussian"}}

        elif x_type == "newton.geometry.Gaussian":
            fields = {
                name: deserialize(value, callback, f"{path}.{name}" if path else name, format_type, cache)
                for name, value in x["data"].items()
            }
            fields["sorting_mode"] = Gaussian.SortingMode(int(fields["sorting_mode"]))
            gaussian = Gaussian(**fields)
            cache_index = x.get("cache_index")
            if cache is not None and cache_index is not None:
                cache.try_register_pointer_and_value_and_index(
                    _gaussian_key_from_object(gaussian), gaussian, int(cache_index)
                )
            return gaussian

        elif x_type == "newton.geometry.Mesh":
            try:
                mesh_data = x["data"]
                vertices = deserialize_ndarray(mesh_data["vertices"], format_type, cache)
                indices = deserialize_ndarray(mesh_data["indices"], format_type, cache)
                # Create the mesh without computing inertia since we'll restore the saved values
                mesh = Mesh(
                    vertices=vertices,
                    indices=indices,
                    compute_inertia=False,
                    is_solid=mesh_data["is_solid"],
                    maxhullvert=mesh_data["maxhullvert"],
                    color=mesh_data.get("color"),
                    opacity=mesh_data.get("opacity"),
                )

                # Restore the saved inertia properties
                mesh.has_inertia = mesh_data["has_inertia"]
                mesh.mass = mesh_data["mass"]
                mesh.com = wp.vec3(*mesh_data["com"])
                # Accept legacy recordings that stored mesh inertia as "I".
                inertia_data = mesh_data.get("inertia")
                if inertia_data is None:
                    inertia_data = mesh_data["I"]
                mesh.inertia = wp.mat33(deserialize_ndarray(inertia_data, format_type, cache))
                # Optimization: single dict lookup
                cache_index = x.get("cache_index")
                if cache is not None and cache_index is not None:
                    mesh_key = _mesh_key_from_object(mesh)
                    cache.try_register_pointer_and_value_and_index(mesh_key, mesh, int(cache_index))
                return mesh
            except Exception as e:
                logger.warning("[Recorder] Failed to deserialize Mesh at '%s': %s", path, e)
                return None

        elif x_type == "callable":
            # Return None for callables as they can't be serialized/deserialized
            return None

        return x

    result = deserialize(data, callback, format_type=format_type, cache=cache)

    def _resolve_cache_refs(obj):
        if isinstance(obj, Mapping):
            # Optimization: single dict lookup instead of checking membership then accessing
            cache_ref = obj.get("__cache_ref__")
            if cache_ref is not None:
                idx = int(cache_ref["index"])
                # Will raise KeyError with clear message if still missing
                return cache.try_get_value(idx) if cache is not None else obj
            # Recurse into dict
            return {k: _resolve_cache_refs(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_resolve_cache_refs(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_resolve_cache_refs(v) for v in obj)
        if isinstance(obj, set):
            return {_resolve_cache_refs(v) for v in obj}
        return obj

    # Resolve any forward references now that all definitive objects have populated the cache
    return _resolve_cache_refs(result)


class ViewerFile(ViewerBase):
    """
    File-based viewer backend for Newton physics simulations.

    This backend records simulation data to JSON or binary files using the same
    ViewerBase API as other viewers. It captures model structure and state data
    during simulation for later replay or analysis.

    Format is determined by file extension:
    - .json: Human-readable JSON format
    - .bin: Binary CBOR2 format (more efficient)
    """

    def __init__(
        self,
        output_path: str,
        auto_save: bool = True,
        save_interval: int = 100,
        max_history_size: int | None = None,
    ):
        """
        Initialize the File viewer backend for Newton physics simulations.

        Args:
            output_path: Path to the output file (.json or .bin)
            auto_save: If True, automatically save periodically during recording
            save_interval: Number of frames between auto-saves (when auto_save=True)
            max_history_size: Maximum number of states to keep in memory.
                If None, uses unlimited history. If set, keeps only the last N states.
        """
        super().__init__()

        if not output_path:
            raise ValueError("output_path must be a non-empty path")
        self.output_path = Path(output_path)
        self.auto_save = auto_save
        self.save_interval = save_interval

        # Recording storage
        if max_history_size is None:
            self.history: list[dict] = []
        else:
            self.history: RingBuffer[dict] = RingBuffer(max_history_size)
        self.raw_model: Model | None = None
        self.deserialized_model: dict | None = None

        self._frame_count = 0
        self._model_recorded = False
        self._running = True

    @override
    def set_model(self, model: Model | None):
        """Override set_model to record the model when it is set.

        Args:
            model: Model to bind to this viewer.
        """
        super().set_model(model)

        if model is not None and not self._model_recorded:
            self.record_model(model)
            self._model_recorded = True

    @override
    def _log_deformable_visual_meshes(self, state: State):
        # A recording holds simulation data only; display options are no-ops here, as for
        # the other show_* flags, and playback skins the meshes when it renders them.
        return

    @override
    def log_state(self, state: State):
        """Record a state snapshot in addition to the base viewer processing.

        Args:
            state: Current simulation state to record.
        """
        super().log_state(state)

        # Record the state
        self.record(state)
        self._frame_count += 1

        # Auto-save if enabled
        if self.auto_save and self._frame_count % self.save_interval == 0:
            self._save_recording()

    @override
    def is_running(self) -> bool:
        """Report whether the file viewer should continue recording.

        Returns:
            bool: False after :meth:`close` has been called.
        """
        return self._running

    def save_recording(self, file_path: str | None = None, verbose: bool = False):
        """Save the recorded data to file.

        Args:
            file_path: Optional override for the output path. If omitted, uses
                the ``output_path`` from construction.
            verbose: If True, log status output on success/failure.
        """
        effective_path = file_path if file_path is not None else str(self.output_path)
        self._save_recording(effective_path, verbose=verbose)

    def _save_recording(self, file_path: str | None = None, verbose: bool = True):
        """Internal method to save recording."""
        try:
            effective_path = file_path if file_path is not None else str(self.output_path)
            self._save_to_file(effective_path)
            if verbose:
                logger.info("Recording saved to %s (%s frames)", effective_path, self._frame_count)
        except Exception as e:
            if verbose:
                logger.error("Failed to save recording: %s", e)

    def record(self, state: State):
        """Record a snapshot of the provided simulation state.

        Args:
            state: State to snapshot into the recording history.
        """
        state_data = {}
        for name, value in state.__dict__.items():
            if isinstance(value, wp.array):
                state_data[name] = wp.clone(value)
        self.history.append(state_data)

    def playback(self, state: State, frame_id: int):
        """Restore a state snapshot from history into a State object.

        Args:
            state: Destination state object to populate.
            frame_id: Frame index to load from history.
        """
        if not (0 <= frame_id < len(self.history)):
            logger.warning("frame_id %s is out of bounds. Playback skipped.", frame_id)
            return

        state_data = self.history[frame_id]
        for name, value_wp in state_data.items():
            if hasattr(state, name):
                setattr(state, name, value_wp)

    def record_model(self, model: Model):
        """Record a reference to the simulation model for later serialization.

        Args:
            model: Model to keep for serialization.
        """
        self.raw_model = model

    def playback_model(self, model: Model):
        """Populate a Model instance from loaded recording data.

        Gaussian shapes are rebuilt from per-model copies of the recorded
        assets; see :meth:`load_model`.

        Args:
            model: Destination model object to populate.

        Raises:
            ValueError: If the model already has deformable visual meshes and the
                recording's meshes or element counts do not match them.
        """
        if not self.deserialized_model:
            logger.warning("No model data to playback.")
            return

        def post_load_init_callback(target_obj, path):
            if isinstance(target_obj, Mesh):
                target_obj.finalize()

        transfer_to_model(self.deserialized_model, model, post_load_init_callback)
        model._deformable_visual_gaussian_batch = None

        if model.gaussians_count:
            # The recording keeps each shape's Gaussian source index, but not the device buffers
            # or the BVH, which this process must build again. Finalizing stores both on the
            # asset, so every loaded model gets its own copy of each recorded asset and keeps
            # it alive through shape_source; loading a second model does not free the first's.
            # The arrays go where the other restored arrays went.
            device = model.shape_source_ptr.device
            copies: dict[int, Gaussian] = {}
            gaussians: list[Gaussian.Data | None] = [None] * model.gaussians_count
            sources = model.shape_source_ptr.numpy()
            shape_source = list(model.shape_source)
            for shape, geometry in enumerate(shape_source):
                if not isinstance(geometry, Gaussian):
                    continue
                index = int(sources[shape])
                copy = copies.get(index)
                if copy is None:
                    copy = Gaussian(**{name: getattr(geometry, name) for name in _GAUSSIAN_RECORD_FIELDS})
                    copies[index] = copy
                shape_source[shape] = copy
                if gaussians[index] is None:
                    gaussians[index] = copy.finalize(device=device)
            model.shape_source = shape_source
            if any(entry is None for entry in gaussians):
                # Recordings written before Gaussian sources were recorded as assets hold them as
                # plain dictionaries; the viewers skip Gaussian shapes without render data.
                logger.warning("[Recorder] The recording has no Gaussian asset data; its Gaussian shapes are skipped.")
                model.gaussians_data = None
            else:
                model._gaussians = gaussians
                model._gaussian_bvhs = [copies[index].bvh for index in range(model.gaussians_count)]
                model.gaussians_data = wp.array(gaussians, dtype=Gaussian.Data, device=device)

    def _save_to_file(self, file_path: str):
        """Save recorded model and history to disk."""
        try:
            format_type = _get_serialization_format(file_path)
        except ValueError:
            if "." not in os.path.basename(file_path):
                file_path = file_path + ".json"
                format_type = "json"
            else:
                raise

        states_to_save = self.history.to_list() if isinstance(self.history, RingBuffer) else self.history
        data_to_save = {"model": self.raw_model, "states": states_to_save}
        array_cache = ArrayCache()
        serialized_data = pointer_as_key(data_to_save, format_type, cache=array_cache)

        if format_type == "json":
            with open(file_path, "w") as f:
                json.dump(serialized_data, f, indent=2)
        elif format_type == "cbor2":
            cbor_data = cbor2.dumps(serialized_data)
            with open(file_path, "wb") as f:
                f.write(cbor_data)

    def _load_from_file(self, file_path: str):
        """Load recording data from disk, replacing current model/history."""
        try:
            format_type = _get_serialization_format(file_path)
        except ValueError:
            if "." not in os.path.basename(file_path):
                json_path = file_path + ".json"
                if os.path.exists(json_path):
                    file_path = json_path
                    format_type = "json"
                else:
                    raise FileNotFoundError(f"File not found: {file_path} (tried .json extension)") from None
            else:
                raise

        if format_type == "json":
            with open(file_path) as f:
                serialized_data = json.load(f)
        elif format_type == "cbor2":
            with open(file_path, "rb") as f:
                file_data = f.read()
            serialized_data = cbor2.loads(file_data)

        array_cache = ArrayCache()
        raw = depointer_as_key(serialized_data, format_type, cache=array_cache)
        self.deserialized_model = raw["model"]

        loaded_states = raw["states"]
        if isinstance(self.history, RingBuffer):
            self.history.from_list(loaded_states)
        else:
            self.history = loaded_states

    # Abstract method implementations (no-ops for file recording)

    @override
    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        dynamic: bool = False,
        opacity: float | None = None,
    ):
        """File viewer does not render meshes.

        Args:
            name: Unique path/name for the mesh.
            points: Mesh vertex positions.
            indices: Mesh triangle indices.
            normals: Optional vertex normals.
            uvs: Optional UV coordinates.
            texture: Optional texture path/URL or image array.
            hidden: Whether the mesh is hidden.
            backface_culling: Whether back-face culling is enabled.
            color: Optional base color as an RGB tuple with values in
                [0, 1]. Used when no texture is provided.
            roughness: Surface roughness in ``[0, 1]``. ``0`` is perfectly
                smooth, ``1`` is fully rough.
            metallic: Metallicity in ``[0, 1]``. ``0`` is dielectric, ``1``
                is metal.
            dynamic: Whether mesh topology may change between frames.
            opacity: Optional display opacity in [0, 1].
        """
        pass

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        if flags & ModelFlags.SHAPE_TYPE_AND_SOURCE and self._shape_geometry_changed():
            raise NotImplementedError(
                "ViewerFile does not support shape geometry changes such as body variant selection."
            )
        super().notify_model_changed(flags)

    @override
    def log_instances(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
        opacities: wp.array[wp.float32] | None = None,
    ):
        """File viewer does not render instances.

        Args:
            name: Unique path/name for the instance batch.
            mesh: Name of the base mesh.
            xforms: Optional per-instance transforms.
            scales: Optional per-instance scales.
            colors: Optional per-instance colors.
            materials: Optional per-instance material parameters.
            hidden: Whether the instance batch is hidden.
            opacities: Optional per-instance opacity values.
        """
        pass

    @override
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """File viewer does not render line primitives.

        Args:
            name: Unique path/name for the line batch.
            starts: Optional line start points.
            ends: Optional line end points.
            colors: Optional per-line colors or a shared RGB triplet.
            width: Line width hint.
            hidden: Whether the line batch is hidden.
        """
        pass

    @override
    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None) = None,
        hidden: bool = False,
    ):
        """File viewer does not render point primitives.

        Args:
            name: Unique path/name for the point batch.
            points: Optional point positions.
            radii: Optional per-point radii or a shared radius.
            colors: Optional per-point colors or a shared RGB triplet.
            hidden: Whether the point batch is hidden.
        """
        pass

    @override
    def log_array(self, name: str, array: wp.array[Any] | np.ndarray):
        """File viewer does not visualize generic arrays.

        Args:
            name: Unique path/name for the array signal.
            array: Array data to visualize.
        """
        pass

    @override
    def log_scalar(self, name: str, value: int | float | bool | np.number, *, clear: bool = False, smoothing: int = 1):
        """File viewer does not visualize scalar signals.

        Args:
            name: Unique path/name for the scalar signal.
            value: Scalar value to visualize.
            clear: Ignored by this backend.
            smoothing: Ignored by this backend.
        """
        pass

    @override
    def end_frame(self):
        """No frame rendering needed for file viewer."""
        pass

    @override
    def apply_forces(self, state: State):
        """File viewer does not apply interactive forces.

        Args:
            state: Current simulation state.
        """
        pass

    @override
    def close(self):
        """Save final recording and cleanup."""
        if self._frame_count > 0:
            self._save_recording()
        self._running = False
        logger.info("ViewerFile closed. Total frames recorded: %s", self._frame_count)

    def load_recording(self, file_path: str | None = None, verbose: bool = False):
        """Load a previously recorded file for playback.

        After loading, use load_model() and load_state() to restore the model
        and state at a given frame.

        Args:
            file_path: Optional override for the file path. If omitted, uses
                the ``output_path`` from construction.
            verbose: If True, log status output after loading.
        """
        effective_path = file_path if file_path is not None else str(self.output_path)
        self._load_from_file(effective_path)
        self._frame_count = len(self.history)
        if verbose:
            logger.info("Loaded recording with %s frames from %s", self._frame_count, effective_path)

    def get_frame_count(self) -> int:
        """Return the number of frames in the loaded or recorded session.

        Returns:
            int: Number of frames available for playback.
        """
        return self._frame_count

    def has_model(self) -> bool:
        """Return whether the loaded recording contains model data.

        Returns:
            bool: True when model data is available for playback.
        """
        return self.deserialized_model is not None

    def load_model(self, model: Model):
        """Restore a Model from the loaded recording.

        Must be called after load_recording(). The given model is populated
        with the recorded model structure (bodies, shapes, etc.). A model that
        already has deformable visual meshes keeps them; the recording must then
        have the same particle, body, triangle and tetrahedron counts, and if it
        holds visual meshes, the same ones (count, kind and vertex count).
        Gaussian shapes get their own copies of the recorded assets, finalized
        on the device that was active during :meth:`load_recording`, so several
        models can be loaded from one recording. A recording made before
        Gaussian assets were recorded loads with a warning and no Gaussian data.

        Args:
            model: A Newton Model instance to populate.

        Raises:
            ValueError: If the model already has deformable visual meshes and the
                recording's meshes or element counts do not match them.
        """
        self.playback_model(model)

    def load_state(self, state: State, frame_id: int):
        """Restore State to a specific frame from the loaded recording.

        Must be called after load_recording(). The given state is updated
        with the state snapshot at frame_id.

        Args:
            state: A Newton State instance to populate.
            frame_id: Frame index in [0, get_frame_count()).
        """
        self.playback(state, frame_id)

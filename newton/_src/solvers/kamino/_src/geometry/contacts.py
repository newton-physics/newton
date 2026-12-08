# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Defines the representation of discrete contacts in Kamino.

This module provides a set of data types and operations that define
the data layout and conventions used to represent discrete contacts
within the Kamino solver. It includes:

- The :class:`ContactsKaminoData` dataclass defining the structure of contact data.

- The :class:`ContactMode` enumeration defining the discrete contact modes
and a member function that generates Warp functions to compute the contact
mode based on local contact velocities.

- Utility functions for constructing contact-local coordinate frames
supporting both a Z-up and X-up convention.

- The :class:`ContactsKamino` container which provides a high-level interface to
  manage contact data, including allocations, access, and common operations,
  and fundamentally serves as the primary output of collision detectors
  as well as a cache of contact data to warm-start physics solvers.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

import numpy as np
import warp as wp

from .....geometry.flags import ShapeFlags
from .....geometry.materials import MaterialPairTable, material_pair_value, resolve_material_pair
from .....math import safe_div
from .....sim.contacts import Contacts, contact_surface_point, contact_surface_separation
from .....sim.enums import FRICTION_ROLLING_BIT, FRICTION_SLIDING_BIT, FRICTION_TORSIONAL_BIT
from .....sim.model import Model
from .....sim.state import State
from ..core.bodies import is_immovable_for_kamino
from ..core.materials import MaterialMixMode, make_get_mixed_material_pair_property
from ..core.model import ModelKamino
from ..core.types import (
    to_warp_int32_array,
)
from .keying import build_pair_key2

logger = logging.getLogger(__name__)

###
# Module interface
###

__all__ = [
    "DEFAULT_GEOM_PAIR_CONTACT_GAP",
    "DEFAULT_GEOM_PAIR_MAX_CONTACTS",
    "DEFAULT_TRIANGLE_MAX_PAIRS",
    "DEFAULT_WORLD_MAX_CONTACTS",
    "ContactMode",
    "ContactsKamino",
    "ContactsKaminoData",
    "convert_contacts_kamino_to_newton",
    "convert_contacts_newton_to_kamino",
    "make_contact_frame_xnorm",
    "make_contact_frame_znorm",
    "prepare_deterministic_contact_slots",
    "rebase_contacts_newton",
]


###
# Module configs
###

wp.set_module_options(
    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False, "default_grid_stride": False}
)


###
# Constants
###

DEFAULT_WORLD_MAX_CONTACTS: int = 128
"""
The global default for maximum number of contacts per world.
Used when allocating contact data without a specified capacity.
Set to `128`.
"""

DEFAULT_GEOM_PAIR_MAX_CONTACTS: int = 12
"""
The global default for maximum number of contacts per geom-pair.
Used when allocating contact data without a specified capacity.
Ignored for mesh-based collisions.
Set to `12` (with box-box collisions being a prototypical case).
"""

DEFAULT_TRIANGLE_MAX_PAIRS: int = 1_000_000
"""
The global default for maximum number of triangle pairs to consider in the narrow-phase.
Used only when the model contains triangle meshes or heightfields.
Defaults to `1_000_000`.
"""

DEFAULT_GEOM_PAIR_CONTACT_GAP: float = 1e-5
"""
The global default for the per-geometry detection gap [m].
Applied as a floor to each per-geometry gap value during pipeline
initialization so that every geometry has at least this detection
threshold.
Set to `1e-5`.
"""

UNREACHABLE_CONTACT_SPEED_SCALE: float = 2.0
"""
The safety factor on the normal approach velocity of the contact points when culling
the speculative contacts that cannot close their gap within the step.

Covers an approach velocity that doubles within the step, e.g. under strong actuation.
"""

UNREACHABLE_CONTACT_SPEED_MARGIN: float = 1.0
"""
The normal velocity [m/s] that the contact points of a speculative contact are assumed
to possibly gain within the step, on top of their scaled approach velocity.

Covers contacts whose points start nearly at rest, e.g. a foot about to touch down. Without
this margin, legged robots stepping at 1 ms miss impacts of up to about 1 m/s.
"""


###
# Types
###


class ContactMode(IntEnum):
    """An enumeration of discrete-contact modes."""

    ###
    # Contact Modes
    ###

    INACTIVE = -1
    """Indicates that contact is inactive (i.e. separated)."""

    OPENING = 0
    """Indicates that contact was previously closed (i.e. STICKING or SLIDING) and is now opening."""

    STICKING = 1
    """Indicates that contact is persisting (i.e. closed) without relative tangential motion."""

    SLIDING = 2
    """Indicates that contact is persisting (i.e. closed) with relative tangential motion."""

    ###
    # Utility Constants
    ###

    DEFAULT_VN_MIN = 1e-3
    """The minimum normal velocity threshold for determining contact open or closed modes."""

    DEFAULT_VT_MIN = 1e-3
    """The minimum tangential velocity threshold for determining contact stick or slip modes."""

    ###
    # Utility Functions
    ###

    @staticmethod
    def make_compute_mode_func(vn_tol: float = DEFAULT_VN_MIN, vt_tol: float = DEFAULT_VT_MIN):
        # Ensure tolerances are non-negative
        if vn_tol < 0.0:
            raise ValueError("ContactMode: vn_tol must be non-negative")
        if vt_tol < 0.0:
            raise ValueError("ContactMode: vt_tol must be non-negative")

        # Generate the compute mode function based on the specified tolerances
        @wp.func
        def _compute_mode(v: wp.vec3f) -> wp.int32:
            """
            Computes the discrete contact mode based on the contact velocity.

            Args:
                v: The contact velocity expressed in the local contact frame.

            Returns:
                The discrete contact mode as an integer value.
            """
            # Decompose the velocity into the normal and tangential components
            v_N = v.z
            v_T_norm = wp.sqrt(v.x * v.x + v.y * v.y)

            # Determine the contact mode
            mode = wp.int32(ContactMode.OPENING)
            if v_N <= wp.float32(vn_tol):
                if v_T_norm <= wp.float32(vt_tol):
                    mode = ContactMode.STICKING
                else:
                    mode = ContactMode.SLIDING

            # Return the resulting contact mode integer
            return mode

        # Return the generated compute mode function
        return _compute_mode


@dataclass
class ContactsKaminoData:
    """
    An SoA-based container to hold time-varying contact data of a set of contact elements.

    This container is intended as the final output of collision detectors and as input to solvers.
    """

    @staticmethod
    def _default_num_world_max_contacts() -> list[int]:
        return [0]

    model_max_contacts_host: int = 0
    """
    Host-side cache of the maximum number of contacts allocated across all worlds.
    Intended for managing data allocations and setting thread sizes in kernels.
    """

    world_max_contacts_host: list[int] = field(default_factory=_default_num_world_max_contacts)
    """
    Host-side cache of the maximum number of contacts allocated per world.
    Intended for managing data allocations and setting thread sizes in kernels.
    """

    model_max_contacts: wp.array[wp.int32] | None = None
    """
    The number of contacts pre-allocated across all worlds in the model.
    Shape of ``(1,)``.
    """

    model_active_contacts: wp.array[wp.int32] | None = None
    """
    The number of active contacts detected across all worlds in the model.
    Shape of ``(1,)``.
    """

    world_max_contacts: wp.array[wp.int32] | None = None
    """
    The maximum number of contacts pre-allocated for each world.
    Shape of ``(num_worlds,)``.
    """

    world_active_contacts: wp.array[wp.int32] | None = None
    """
    The number of active contacts detected in each world.
    Shape of ``(num_worlds,)``.
    """

    _contact_overflow_warning_emitted: wp.array[wp.int32] | None = None
    """Internal flag to track contact-buffer overflow warning messages."""

    wid: wp.array[wp.int32] | None = None
    """
    The world index of each active contact.
    Shape of ``(model_max_contacts_host,)``.
    """

    cid: wp.array[wp.int32] | None = None
    """
    The contact index of each active contact w.r.t its world.
    Shape of ``(model_max_contacts_host,)``.
    """

    gid_AB: wp.array[wp.vec2i] | None = None
    """
    The geometry indices of the geometry-pair AB associated with each active contact.
    Shape of ``(model_max_contacts_host,)``.
    """

    bid_AB: wp.array[wp.vec2i] | None = None
    """
    The body indices of the body-pair AB associated with each active contact.
    Shape of ``(model_max_contacts_host,)``.
    """

    position_A: wp.array[wp.vec3f] | None = None
    """
    The position of each active contact on the associated body-A in world coordinates.
    Shape of ``(model_max_contacts_host,)``.
    """

    position_B: wp.array[wp.vec3f] | None = None
    """
    The position of each active contact on the associated body-B in world coordinates.
    Shape of ``(model_max_contacts_host,)``.
    """

    gapfunc: wp.array[wp.vec4f] | None = None
    """
    Gap-function of each active contact, format ``(xyz: normal, w: signed_distance)``.
    The ``w`` component stores the signed distance between margin-shifted surfaces:
    negative means penetration past the resting separation, positive means separation
    within the detection gap.
    Shape of ``(model_max_contacts_host,)``.
    """

    frame: wp.array[wp.quatf] | None = None
    """
    The coordinate frame of each active contact as a rotation quaternion w.r.t the world.
    Shape of ``(model_max_contacts_host,)``.
    """

    material: wp.array[wp.vec2f] | None = None
    """
    The material properties of each active contact with format `(0: friction, 1: restitution)`.
    Shape of ``(model_max_contacts_host,)``.
    """

    angular_friction: wp.array[wp.vec2f] | None = None
    """Torsional and rolling friction coefficients [m], mixed per shape pair like the sliding friction.

    Shape of ``(model_max_contacts_host,)``; used by spatial LOX contacts.
    """

    stiffness: wp.array[wp.float32] | None = None
    """Normal stiffness of each active contact [N/m], transported from Newton contacts.

    Shape of ``(model_max_contacts_host,)``. Positive per-contact
    ``rigid_contact_stiffness`` takes precedence when compliance is enabled.
    Zero selects shape-material fallback on PADMM/SCC and hard contact on LOX.
    """

    damping: wp.array[wp.float32] | None = None
    """Normal damping of each active contact [N s/m]; used with a positive :attr:`stiffness`.

    Shape of ``(model_max_contacts_host,)``. Transported from Newton's per-contact
    ``rigid_contact_damping``; used by compliant PADMM, SCC, and LOX contacts.
    """

    margins: wp.array[wp.vec2f] | None = None
    """
    The shape-pair margins of each active contact.
    Shape of ``(model_max_contacts_host,)``.
    """

    key: wp.array[wp.uint64] | None = None
    """
    Integer key uniquely identifying each active contact.
    The per-contact key assignment is implementation-dependent, but is typically
    computed from the A/B geom-pair index as well as additional information such as:
    - the triangle index
    - shape-specific topological data
    - contact index w.r.t the geom-pair
    Shape of ``(model_max_contacts_host,)``.
    """

    reaction: wp.array[wp.vec3f] | None = None
    """
    The 3D contact reaction (force/impulse) expressed in the respective local contact frame.
    This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
    Shape of ``(model_max_contacts_host,)``.
    """

    velocity: wp.array[wp.vec3f] | None = None
    """
    The 3D contact velocity expressed in the respective local contact frame.
    This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
    Shape of ``(model_max_contacts_host,)``.
    """

    mode: wp.array[wp.int32] | None = None
    """
    The discrete contact mode expressed as an integer value.
    The possible values correspond to those of the :class:`ContactMode`.
    This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
    Shape of ``(model_max_contacts_host,)``.
    """

    remap: wp.array[wp.int32] | None = None
    """
    Per-contact mapping back to the source contact index when converted from Newton :class:`Contacts`.
    Shape of ``(model_max_contacts_host,)``.

    Populated by :func:`convert_contacts_newton_to_kamino` so that each Kamino
    contact knows which original Newton contact it was generated from; entries
    default to ``-1`` for unmapped/inactive contacts.

    Consumed by :func:`convert_contacts_kamino_to_newton` along the
    existing-contacts path (``clear_output=False``) to write each contact's
    converted wrench back into the matching Newton slot. Only allocated when
    :class:`ContactsKamino` is constructed with ``remappable=True``.
    """

    def clear(self):
        """
        Clears the count of active contacts.
        """
        self.model_active_contacts.zero_()
        self.world_active_contacts.zero_()
        if self._contact_overflow_warning_emitted is not None:
            self._contact_overflow_warning_emitted.zero_()
        if self.remap is not None:
            self.remap.fill_(-1)

    def reset(self):
        """
        Clears the count of active contacts and resets contact data
        to sentinel values, indicating an empty set of contacts.
        """
        self.clear()
        self.wid.fill_(-1)
        self.cid.fill_(-1)
        self.gid_AB.fill_(wp.vec2i(-1, -1))
        self.bid_AB.fill_(wp.vec2i(-1, -1))
        self.mode.fill_(ContactMode.INACTIVE)
        self.reaction.zero_()
        self.velocity.zero_()


###
# Functions
###

COS_PI_6 = wp.constant(0.8660254037844387)


@wp.func
def make_contact_frame_znorm(n: wp.vec3f) -> wp.mat33f:
    n = wp.normalize(n)
    if wp.abs(n[0]) < COS_PI_6:
        e = wp.vec3f(1.0, 0.0, 0.0)
    else:
        e = wp.vec3f(0.0, 1.0, 0.0)
    o = wp.normalize(wp.cross(n, e))
    t = wp.normalize(wp.cross(o, n))
    return wp.mat33f(t.x, o.x, n.x, t.y, o.y, n.y, t.z, o.z, n.z)


@wp.func
def make_contact_frame_xnorm(n: wp.vec3f) -> wp.mat33f:
    n = wp.normalize(n)
    if wp.abs(n[0]) < COS_PI_6:
        e = wp.vec3f(1.0, 0.0, 0.0)
    else:
        e = wp.vec3f(0.0, 1.0, 0.0)
    o = wp.normalize(wp.cross(n, e))
    t = wp.normalize(wp.cross(o, n))
    return wp.mat33f(n.x, t.x, o.x, n.y, t.y, o.y, n.z, t.z, o.z)


@wp.func
def _print_world_contact_capacity_warning():
    wp.printf("Warning: Kamino per-world contact capacity exceeded. Increase the per-world contact capacity.\n")


@wp.func
def _print_model_contact_capacity_warning():
    wp.printf("Warning: Kamino model contact capacity exceeded. Increase the model contact capacity.\n")


@wp.func
def reserve_contact_capacity(
    model_max_contacts: wp.int32,
    world_max_contacts: wp.int32,
    wid: wp.int32,
    num_contacts: wp.int32,
    contact_model_num: wp.array[wp.int32],
    contact_world_num: wp.array[wp.int32],
    contact_overflow_warning_emitted: wp.array[wp.int32],
) -> wp.vec3i:
    """Reserve contact capacity atomically in the per-world and model counters.

    Args:
        model_max_contacts: Contact capacity of the model buffer.
        world_max_contacts: Contact capacity of world ``wid``.
        wid: World index of the contacts to reserve.
        num_contacts: Number of contacts requested.
        contact_model_num: Model-level active contact counter, shape ``(1,)``.
        contact_world_num: Per-world active contact counters, shape ``(num_worlds,)``.
        contact_overflow_warning_emitted: One-time overflow warning flag, shape ``(1,)``.

    Returns:
        ``(num_reserved, world_contact_index, model_index)``. ``num_reserved`` is ``0`` when no
        capacity was reserved, in which case both indices are ``-1``. It can be smaller than
        ``num_contacts``; callers requesting more than one contact must write only
        ``num_reserved`` contacts starting at ``world_contact_index`` and ``model_index``.
    """
    # Note: the world counter must be incremented first to ensure that once
    # a thread increments the global counter, it won't decrease it again after
    # because its world is saturated (leading to potential non-unique
    # mcid in other threads working on other worlds)
    # The decrease to the world counter if the model is saturated is not
    # problematic because the model is saturated for all threads in all worlds anyway.
    wcio = wp.atomic_add(contact_world_num, wid, num_contacts)
    if wcio >= world_max_contacts:
        wp.atomic_sub(contact_world_num, wid, num_contacts)
        if wp.atomic_exch(contact_overflow_warning_emitted, 0, 1) == 0:
            _print_world_contact_capacity_warning()
        return wp.vec3i(0, -1, -1)

    # Handle case where this thread saturated the world and only partial contacts can be written
    max_num_contacts = wp.min(world_max_contacts - wcio, num_contacts)
    if max_num_contacts < num_contacts:
        # Keep the world counter equal to the number of contacts retained.
        wp.atomic_sub(contact_world_num, wid, num_contacts - max_num_contacts)
        if wp.atomic_exch(contact_overflow_warning_emitted, 0, 1) == 0:
            _print_world_contact_capacity_warning()

    # Reserve model capacity only after the world reservation has been capped.
    mcio = wp.atomic_add(contact_model_num, 0, max_num_contacts)
    if mcio >= model_max_contacts:
        wp.atomic_sub(contact_model_num, 0, max_num_contacts)
        # Model saturation applies to every world, so this rollback is safe.
        wp.atomic_sub(contact_world_num, wid, max_num_contacts)
        if wp.atomic_exch(contact_overflow_warning_emitted, 0, 1) == 0:
            _print_model_contact_capacity_warning()
        return wp.vec3i(0, -1, -1)

    # Handle case where this thread saturated the model and only partial contacts can be written
    max_num_contacts_prev = max_num_contacts
    max_num_contacts = wp.min(model_max_contacts - mcio, max_num_contacts_prev)
    if max_num_contacts < max_num_contacts_prev:
        # Release capacity for contacts that cannot fit in the model buffer.
        wp.atomic_sub(contact_model_num, 0, max_num_contacts_prev - max_num_contacts)
        wp.atomic_sub(contact_world_num, wid, max_num_contacts_prev - max_num_contacts)
        if wp.atomic_exch(contact_overflow_warning_emitted, 0, 1) == 0:
            _print_model_contact_capacity_warning()

    return wp.vec3i(max_num_contacts, wcio, mcio)


###
# Interfaces
###


class ContactsKamino:
    """
    Provides a high-level interface to manage contact data,
    including allocations, access, and common operations.

    This container provides the primary output of collision detectors
    as well as a cache of contact data to warm-start physics solvers.
    """

    def __init__(
        self,
        model: ModelKamino | None = None,
        capacity: int | list[int] | None = None,
        default_max_contacts: int | None = None,
        device: wp.DeviceLike = None,
        remappable: bool = False,
    ):
        """
        Initializes a new ContactsKamino container.

        Args:
            model:
                The model container holding the time-invariant data of the system being simulated.
                If provided, the contacts will be finalized using the contact allocation meta-data of the model.
                Cannot be specified together with `capacity`.
                If `None``, and `capacity` is also `None`, the contacts will be created empty without
                allocating data, and can be finalized later by providing model/capacity to `finalize`.
            capacity:
                The maximum number of contacts to allocate if no model is provided.
                If an integer is provided, it specifies the capacity for a single world.
                If a list of integers is provided, it specifies the capacity for each world.
                Cannot be specified together with `model`.
            default_max_contacts:
                The default maximum number of contacts per world, if no model and no positive capacity
                are provided.
                If `None`, uses the default value of 128.
            device:
                The device on which to allocate the contacts data.
            remappable:
                Whether to allocate a buffer necessary for consistent mapping of Kamino and Newton
                contacts during conversions. Defaults to `False`, to be set to `True` if these
                contacts need to be converted from/to Newton contacts (e.g. if Kamino is used
                through the Newton API).
        """
        # Declare and initialize the default maximum number of contacts per world
        self._default_max_world_contacts: int = DEFAULT_WORLD_MAX_CONTACTS
        if default_max_contacts is not None:
            self._default_max_world_contacts = default_max_contacts

        # Cache the target device for all memory allocations
        self._device: wp.DeviceLike = None

        # Declare the contacts data container and initialize it to empty
        self._data: ContactsKaminoData = ContactsKaminoData()

        # If a capacity is specified, finalize the contacts data allocation
        if model is not None or capacity is not None:
            self.finalize(model=model, capacity=capacity, device=device, remappable=remappable)

    ###
    # Properties
    ###

    @property
    def default_max_world_contacts(self) -> int:
        """
        Returns the default maximum number of contacts per world.
        This value is used when the capacity at allocation-time is unspecified or equals 0.
        """
        return self._default_max_world_contacts

    @default_max_world_contacts.setter
    def default_max_world_contacts(self, max_contacts: int):
        """
        Sets the default maximum number of contacts per world.

        Args:
            max_contacts: The maximum number of contacts per world.
        """
        if max_contacts < 0:
            raise ValueError("max_contacts must be a non-negative integer")
        self._default_max_world_contacts = max_contacts

    @property
    def device(self) -> wp.DeviceLike:
        """
        Returns the device on which the contacts data is allocated.
        """
        return self._device

    @property
    def data(self) -> ContactsKaminoData:
        """
        Returns the managed contacts data container.
        """
        self._assert_has_data()
        return self._data

    @property
    def model_max_contacts_host(self) -> int:
        """
        Returns the host-side cache of the maximum number of contacts allocated across all worlds.
        Intended for managing data allocations and setting thread sizes in kernels.
        """
        self._assert_has_data()
        return self._data.model_max_contacts_host

    @property
    def world_max_contacts_host(self) -> list[int]:
        """
        Returns the host-side cache of the maximum number of contacts allocated per world.
        Intended for managing data allocations and setting thread sizes in kernels.
        """
        self._assert_has_data()
        return self._data.world_max_contacts_host

    @property
    def model_max_contacts(self) -> wp.array[wp.int32]:
        """
        Returns the maximum number contacts pre-allocated across all worlds in the model.
        Shape of ``(1,)``.
        """
        self._assert_has_data()
        return self._data.model_max_contacts

    @property
    def model_active_contacts(self) -> wp.array[wp.int32]:
        """
        Returns the number of active contacts detected across all worlds in the model.
        Shape of ``(1,)``.
        """
        self._assert_has_data()
        return self._data.model_active_contacts

    @property
    def world_max_contacts(self) -> wp.array[wp.int32]:
        """
        Returns the maximum number of contacts pre-allocated for each world.
        Shape of ``(num_worlds,)``.
        """
        self._assert_has_data()
        return self._data.world_max_contacts

    @property
    def world_active_contacts(self) -> wp.array[wp.int32]:
        """
        Returns the number of active contacts detected in each world.
        Shape of ``(num_worlds,)``.
        """
        self._assert_has_data()
        return self._data.world_active_contacts

    @property
    def wid(self) -> wp.array[wp.int32]:
        """
        Returns the world index of each active contact.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.wid

    @property
    def cid(self) -> wp.array[wp.int32]:
        """
        Returns the contact index of each active contact w.r.t its world.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.cid

    @property
    def gid_AB(self) -> wp.array[wp.vec2i]:
        """
        Returns the geometry indices of the geometry-pair AB associated with each active contact.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.gid_AB

    @property
    def bid_AB(self) -> wp.array[wp.vec2i]:
        """
        Returns the body indices of the body-pair AB associated with each active contact.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.bid_AB

    @property
    def position_A(self) -> wp.array[wp.vec3f]:
        """
        Returns the position of each active contact on the associated body-A in world coordinates.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.position_A

    @property
    def position_B(self) -> wp.array[wp.vec3f]:
        """
        Returns the position of each active contact on the associated body-B in world coordinates.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.position_B

    @property
    def gapfunc(self) -> wp.array[wp.vec4f]:
        """
        Returns the gap-function of each active contact, packed as``(xyz: normal, w: distance)``.
        Shape of ``(model_max_contacts_host,)``.

        The ``w`` component stores the signed ``distance`` between margin-shifted surfaces:
        - ``w < 0`` means penetration past the resting separation defined by the margin
        - ``w > 0`` means margin-shifted separation within the detection gap
        """
        self._assert_has_data()
        return self._data.gapfunc

    @property
    def frame(self) -> wp.array[wp.quatf]:
        """
        Returns the coordinate frame of each active contact as a rotation quaternion w.r.t the world.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.frame

    @property
    def material(self) -> wp.array[wp.vec2f]:
        """
        Returns the material properties of each active contact with format `(0: friction, 1: restitution)`.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.material

    @property
    def angular_friction(self) -> wp.array[wp.vec2f]:
        """Return per-contact torsional and rolling friction coefficients [m]."""
        self._assert_has_data()
        return self._data.angular_friction

    @property
    def stiffness(self) -> wp.array[wp.float32]:
        """Return normal stiffness [N/m]; zero inherits shape gains on PADMM/SCC and stays hard on LOX."""
        self._assert_has_data()
        return self._data.stiffness

    @property
    def damping(self) -> wp.array[wp.float32]:
        """Return the normal damping of each contact [N s/m], used with a positive stiffness."""
        self._assert_has_data()
        return self._data.damping

    @property
    def margins(self) -> wp.array[wp.vec2f]:
        """
        Returns the effective shape-pair margins of each active contact.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.margins

    @property
    def key(self) -> wp.array[wp.uint64]:
        """
        Returns the integer key uniquely identifying each active contact.
        The per-contact key assignment is implementation-dependent, but is typically
        computed from the A/B geom-pair index as well as additional information such as:
        - the triangle index
        - shape-specific topological data
        - contact index w.r.t the geom-pair
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.key

    @property
    def reaction(self) -> wp.array[wp.vec3f]:
        """
        Returns the 3D contact reaction (force/impulse) expressed in the respective local contact frame.
        This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.reaction

    @property
    def velocity(self) -> wp.array[wp.vec3f]:
        """
        Returns the 3D contact velocity expressed in the respective local contact frame.
        This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.velocity

    @property
    def mode(self) -> wp.array[wp.int32]:
        """
        Returns the discrete contact mode expressed as an integer value.
        The possible values correspond to those of the :class:`ContactMode`.
        This is to be set by solvers at each step, and also facilitates contact visualization and warm-starting.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.mode

    @property
    def remap(self) -> wp.array[wp.int32] | None:
        """
        Returns the remapped contact index of each active contact.
        Shape of ``(model_max_contacts_host,)``.
        """
        self._assert_has_data()
        return self._data.remap

    ###
    # Operations
    ###

    def finalize(
        self,
        model: ModelKamino | None = None,
        capacity: int | list[int] | None = None,
        device: wp.DeviceLike = None,
        remappable: bool = False,
    ):
        """
        Finalizes the contacts data allocations based on the specified model or capacity.

        Args:
            model:
                The model container holding the time-invariant data of the system being simulated.
                If provided, the contacts will be finalized using the contact allocation meta-data of the model.
                Cannot be specified together with `capacity`.
            capacity:
                The maximum number of contacts to allocate if no model is provided.
                If an integer is provided, it specifies the capacity for a single world.
                If a list of integers is provided, it specifies the capacity for each world.
                Cannot be specified together with `model`.
            device:
                The device on which to allocate the contacts data, if no model is provided.
            remappable:
                Whether to allocate a buffer necessary for consistent mapping of Kamino and Newton
                contacts during conversions. Defaults to `False`, to be set to `True` if these
                contacts need to be converted from/to Newton contacts (e.g. if Kamino is used
                through the Newton API).
        """
        # Raise errors if both model and capacity are provided or both are None
        if model is not None and capacity is not None:
            raise ValueError("Expected either 'model' or 'capacity' argument to be provided, but not both.")
        if model is None and capacity is None:
            raise ValueError("Expected either 'model' or 'capacity' argument to be provided, but got neither")

        # The memory allocation requires the total number of contacts (over multiple worlds)
        # as well as the contacts capacities for each world. Corresponding sizes are defaulted to 0 (empty).
        model_max_contacts = 0
        world_max_contacts = [0]

        # If a model is provided, extract the required contacts capacity from that
        if model is not None:
            model_max_contacts: int = 0
            world_max_contacts: list[int] = [0 for _ in range(model.size.num_worlds)]
            if model.geoms.model_minimum_contacts > 0:
                model_max_contacts = model.geoms.model_minimum_contacts
                world_max_contacts = model.geoms.world_minimum_contacts
            else:
                num_worlds = model.size.num_worlds
                world_max_contacts = [model_max_contacts // num_worlds] * num_worlds
            capacity = world_max_contacts
            self._device = model.device
        else:
            self._device = device

        # If the capacity is a list, this means we are allocating for multiple worlds
        if isinstance(capacity, list):
            if len(capacity) == 0:
                raise ValueError("`capacity` must be an non-empty list")
            for i in range(len(capacity)):
                if capacity[i] < 0:
                    raise ValueError(f"`capacity[{i}]` must be a non-negative integer")
                if capacity[i] == 0:
                    capacity[i] = self._default_max_world_contacts
            model_max_contacts = sum(capacity)
            world_max_contacts = capacity

        # If the capacity is a single integer, this means we are allocating for a single world
        elif isinstance(capacity, int):
            if capacity < 0:
                raise ValueError("`capacity` must be a non-negative integer")
            if capacity == 0:
                capacity = self._default_max_world_contacts
            model_max_contacts = capacity
            world_max_contacts = [capacity]

        else:
            raise TypeError("`capacity` must be an integer or a list of integers")

        # Skip allocation if there are no contacts to allocate
        if model_max_contacts == 0:
            logger.debug("ContactsKamino: Skipping contact data allocations since total requested capacity was `0`.")
            return

        # Allocate the contacts data on the specified device
        with wp.ScopedDevice(self._device):
            self._data = ContactsKaminoData(
                model_max_contacts_host=model_max_contacts,
                world_max_contacts_host=world_max_contacts,
                model_max_contacts=to_warp_int32_array([model_max_contacts]),
                model_active_contacts=wp.zeros(shape=1, dtype=wp.int32),
                world_max_contacts=to_warp_int32_array(world_max_contacts),
                world_active_contacts=wp.zeros(shape=len(world_max_contacts), dtype=wp.int32),
                _contact_overflow_warning_emitted=wp.zeros(shape=1, dtype=wp.int32),
                wid=wp.full(value=-1, shape=(model_max_contacts,), dtype=wp.int32),
                cid=wp.full(value=-1, shape=(model_max_contacts,), dtype=wp.int32),
                gid_AB=wp.full(value=wp.vec2i(-1, -1), shape=(model_max_contacts,), dtype=wp.vec2i),
                bid_AB=wp.full(value=wp.vec2i(-1, -1), shape=(model_max_contacts,), dtype=wp.vec2i),
                position_A=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec3f),
                position_B=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec3f),
                gapfunc=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec4f),
                frame=wp.zeros(shape=(model_max_contacts,), dtype=wp.quatf),
                material=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec2f),
                angular_friction=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec2f),
                stiffness=wp.zeros(shape=(model_max_contacts,), dtype=wp.float32),
                damping=wp.zeros(shape=(model_max_contacts,), dtype=wp.float32),
                margins=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec2f),
                key=wp.zeros(shape=(model_max_contacts,), dtype=wp.uint64),
                reaction=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec3f),
                velocity=wp.zeros(shape=(model_max_contacts,), dtype=wp.vec3f),
                mode=wp.full(value=ContactMode.INACTIVE, shape=(model_max_contacts,), dtype=wp.int32),
                remap=wp.full(value=-1, shape=(model_max_contacts,), dtype=wp.int32) if remappable else None,
            )

    def clear(self):
        """
        Clears the count of active contacts.
        """
        self._assert_has_data()
        if self._data.model_max_contacts_host > 0:
            self._data.clear()

    def reset(self):
        """
        Clears the count of active contacts and resets data to sentinel values.
        """
        self._assert_has_data()
        if self._data.model_max_contacts_host > 0:
            self._data.reset()

    ###
    # Internals
    ###

    def _assert_has_data(self):
        if self._data.model_max_contacts_host == 0:
            raise RuntimeError("ContactsKaminoData has not been allocated. Call `finalize()` before accessing data.")


###
# Conversions - Kernels
###


@functools.cache
def make_convert_contacts_newton_to_kamino(
    friction_mix_mode: MaterialMixMode = MaterialMixMode.AVERAGE,
    restitution_mix_mode: MaterialMixMode = MaterialMixMode.MIN,
    kinematic_only_immovable: bool = False,
    cull_unreachable: bool = False,
    use_material_pairs: bool = False,
    slot_mode: Literal["atomic", "group", "ranked"] = "atomic",
):
    """
    Generates a kernel to convert Newton contacts to the Kamino format.

    Args:
        friction_mix_mode: The mixing mode to use for friction.
        restitution_mix_mode: The mixing mode to use for restitution.
        cull_unreachable: If ``True``, skip the speculative contacts, i.e., the contacts whose
            margin-shifted distance exceeds the kernel's ``contact_dead_zone``, that cannot
            close within the step, given the approach velocity of their points.
        kinematic_only_immovable: Whether only KINEMATIC bodies are immovable,
            see :func:`is_immovable_for_kamino`.
        use_material_pairs: Whether to use authored material pair overrides.
        slot_mode: How a converted contact obtains its output slot. ``"atomic"`` reserves it from
            the atomic counters, in thread-arrival order. ``"group"`` writes no contact: it
            records each accepted contact's ``(world, range)`` group in ``contact_group`` and the
            first and last source index of every group in ``range_bounds``. ``"ranked"`` reads the
            world slot from ``contact_rank`` and adds ``world_model_start`` for the model slot.

    Returns:
        A kernel function that converts Newton contacts to the Kamino format.
    """

    # Without Warp's deterministic mode, which rejects the "atomic" slots; the other slot modes do not need it.
    @wp.kernel(
        module="unique",
        module_options={
            "enable_backward": False,
            "default_grid_stride": False,
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
        },
    )
    def _convert_contacts_newton_to_kamino(
        # Inputs:
        num_worlds: wp.int32,
        kamino_model_max_contacts: wp.array[wp.int32],
        kamino_world_max_contacts: wp.array[wp.int32],
        contact_overflow_warning_emitted: wp.array[wp.int32],
        newton_count: wp.array[wp.int32],
        newton_shape0: wp.array[wp.int32],
        newton_shape1: wp.array[wp.int32],
        newton_point0: wp.array[wp.vec3f],
        newton_point1: wp.array[wp.vec3f],
        newton_offset0: wp.array[wp.vec3f],
        newton_offset1: wp.array[wp.vec3f],
        newton_normal: wp.array[wp.vec3f],
        newton_margin0: wp.array[wp.float32],
        newton_margin1: wp.array[wp.float32],
        newton_force: wp.array[wp.spatial_vectorf],
        newton_stiffness: wp.array[wp.float32],
        newton_damping: wp.array[wp.float32],
        newton_shape_margin: wp.array[wp.float32],
        shape_body: wp.array[wp.int32],
        shape_world: wp.array[wp.int32],
        shape_mu: wp.array[wp.float32],
        material_pair_table: MaterialPairTable,
        shape_material_id: wp.array[wp.int32],
        shape_restitution: wp.array[wp.float32],
        shape_mu_torsional: wp.array[wp.float32],
        shape_mu_rolling: wp.array[wp.float32],
        body_q: wp.array[wp.transformf],
        body_inv_mass: wp.array[wp.float32],
        body_inv_inertia: wp.array[wp.mat33f],
        body_flags: wp.array[wp.int32],
        contact_dead_zone: wp.float32,
        body_qd: wp.array[wp.spatial_vectorf],
        body_com: wp.array[wp.vec3f],
        dt: wp.float32,
        world_dt: wp.array[wp.float32],
        reach_scale: wp.float32,
        reach_speed: wp.float32,
        contact_rank: wp.array[wp.int32],
        world_model_start: wp.array[wp.int32],
        shape_globals_below: wp.array[wp.int32],
        num_ranges: wp.int32,
        # Outputs:
        kamino_model_active: wp.array[wp.int32],
        kamino_world_active: wp.array[wp.int32],
        kamino_wid: wp.array[wp.int32],
        kamino_cid: wp.array[wp.int32],
        kamino_gid_AB: wp.array[wp.vec2i],
        kamino_bid_AB: wp.array[wp.vec2i],
        kamino_position_A: wp.array[wp.vec3f],
        kamino_position_B: wp.array[wp.vec3f],
        kamino_gapfunc: wp.array[wp.vec4f],
        kamino_frame: wp.array[wp.quatf],
        kamino_material: wp.array[wp.vec2f],
        kamino_angular_friction: wp.array[wp.vec2f],
        kamino_stiffness: wp.array[wp.float32],
        kamino_damping: wp.array[wp.float32],
        kamino_margins: wp.array[wp.vec2f],
        kamino_key: wp.array[wp.uint64],
        kamino_reaction: wp.array[wp.vec3f],
        kamino_remap: wp.array[wp.int32],
        contact_group: wp.array[wp.int32],
        range_bounds: wp.array[wp.int32],
    ):
        """
        Convert Newton :class:`Contacts` to Kamino's :class:`ContactsKamino` format.

        Reads body-local contact points from Newton, transforms them to world space,
        and populates the Kamino contact arrays under the A/B convention that
        Kamino's solver core expects: ``bid_B >= 0``, normal points A -> B. When
        Newton's ``shape1`` is world-static (``bid_1 < 0``), shape1 becomes Kamino A
        and shape0 becomes Kamino B (the A<->B swap); otherwise A=shape0, B=shape1.

        Newton's ``rigid_contact_normal`` points from shape0 toward shape1 (A -> B in
        the no-swap case, B -> A in the swap case, which is negated to restore the
        Kamino A->B convention).

        Optionally also converts Newton contact wrenches (the wrench on body0
        by body1 at the CoM of body0, in world) into Kamino's ``reaction`` (the linear
        force on body B by body A in the local contact frame). The linear part is
        invariant to reference-point shifts, so this is a pure rotation into the
        contact frame, with a sign flip in the no-swap case to convert "force on A"
        into "force on B".
        """
        # Retrieve the contact index for this thread
        cid = wp.tid()

        if wp.static(slot_mode == "group"):
            # Inactive and rejected contacts belong to no group.
            contact_group[cid] = -1
        if wp.static(slot_mode == "ranked"):
            # Reuse the group pass's decision; repeating its float filters could disagree on a borderline contact.
            if contact_group[cid] < 0:
                return

        # Skip conversion if this contact index exceeds the number
        # of contacts to convert.
        num_active = newton_count[0]
        if cid >= num_active:
            return

        # Retrieve the shape and body indices for this contact
        sid_0 = newton_shape0[cid]
        sid_1 = newton_shape1[cid]
        # Skip contacts that a coupling filter disabled with negative shape indices
        if sid_0 < 0 or sid_1 < 0:
            return
        bid_0 = shape_body[sid_0]
        bid_1 = shape_body[sid_1]
        wid_0 = shape_world[sid_0]
        wid_1 = shape_world[sid_1]

        # Determine the world index.  Global shapes (shape_world == -1) can
        # collide with shapes from any world, so fall back to the other shape.
        wid = wid_0
        if wid_0 < 0:
            wid = wid_1
        if wid < 0 and num_worlds == 1:
            wid = 0
        if wid < 0 or wid >= num_worlds:
            return

        # Retrieve per-world/global contact capacities
        world_max_contacts = kamino_world_max_contacts[wid]
        model_max_contacts = kamino_model_max_contacts[0]

        # Body-local → world-space
        X_0 = wp.transform_identity()
        if bid_0 >= 0:
            X_0 = body_q[bid_0]
        X_1 = wp.transform_identity()
        if bid_1 >= 0:
            X_1 = body_q[bid_1]

        # Skeleton points for the normal gap; physical surface points for the contact anchors.
        p0_world = wp.transform_point(X_0, newton_point0[cid])
        p1_world = wp.transform_point(X_1, newton_point1[cid])
        margin_0 = newton_margin0[cid]
        margin_1 = newton_margin1[cid]
        offset_scale0 = safe_div(margin_0 - newton_shape_margin[sid_0], margin_0)
        offset_scale1 = safe_div(margin_1 - newton_shape_margin[sid_1], margin_1)
        p0_surf = contact_surface_point(X_0, newton_point0[cid], newton_offset0[cid] * offset_scale0)
        p1_surf = contact_surface_point(X_1, newton_point1[cid], newton_offset1[cid] * offset_scale1)

        # Newton normal points from shape0 → shape1 (A → B).
        # Kamino convention: normal points A → B, with bid_B >= 0.
        normal = newton_normal[cid]

        # Reconstruct the Newton signed contact distance from exported fields:
        # d = dot((p1 - p0), n_a_to_b) - (margin0 + margin1), with n_newton = n_a_to_b
        # and the per-shape surface thicknesses stored in rigid_contact_margin*.
        distance = contact_surface_separation(p0_world, p1_world, normal, margin_0, margin_1)

        # Cull the speculative contacts whose gap exceeds the distance they can close within the step,
        # i.e. a scaled approach velocity plus a margin speed. The dynamics treat separations within
        # the dead-zone as touching, so rounding must not drop a resting contact.
        if wp.static(cull_unreachable and slot_mode != "ranked"):
            if distance > contact_dead_zone:
                v_0 = wp.vec3f(0.0)
                if bid_0 >= 0:
                    qd_0 = body_qd[bid_0]
                    r_0 = p0_world - wp.transform_point(X_0, body_com[bid_0])
                    v_0 = wp.spatial_top(qd_0) + wp.cross(wp.spatial_bottom(qd_0), r_0)
                v_1 = wp.vec3f(0.0)
                if bid_1 >= 0:
                    qd_1 = body_qd[bid_1]
                    r_1 = p1_world - wp.transform_point(X_1, body_com[bid_1])
                    v_1 = wp.spatial_top(qd_1) + wp.cross(wp.spatial_bottom(qd_1), r_1)
                approach_speed = wp.max(0.0, -wp.dot(v_1 - v_0, normal))
                step = dt
                if world_dt:
                    step = world_dt[wid]
                if distance - contact_dead_zone > step * (reach_scale * approach_speed + reach_speed):
                    return

        # Ensure static body is always Kamino A, dynamic body is Kamino B
        if bid_1 < 0:
            # shape1 is world-static → make it Kamino A, shape0 becomes Kamino B.
            # Kamino A→B = shape1→shape0, opposite of Newton's shape0→shape1, so negate.
            gid_A = sid_1
            gid_B = sid_0
            bid_A = bid_1
            bid_B = bid_0
            pos_A = p1_surf
            pos_B = p0_surf
            margin_A = margin_1
            margin_B = margin_0
            normal = -normal
        else:
            # Both dynamic or shape0 is static → keep A=shape0, B=shape1.
            # Newton normal already points A→B, matching Kamino convention.
            gid_A = sid_0
            gid_B = sid_1
            bid_A = bid_0
            bid_B = bid_1
            pos_A = p0_surf
            pos_B = p1_surf
            margin_A = margin_0
            margin_B = margin_1

        # Skip contacts between two bodies that Kamino treats as immovable
        # (both masks are zero, so the Delassus row would be structurally zero).
        # The bid_A == -1 case (world-static A) is intentionally kept: the other
        # endpoint is exercised against an infinite-mass anchor.
        if wp.static(slot_mode != "ranked"):
            if bid_A >= 0 and bid_B >= 0:
                if is_immovable_for_kamino(
                    body_inv_mass[bid_A], body_inv_inertia[bid_A], body_flags[bid_A], kinematic_only_immovable
                ) and is_immovable_for_kamino(
                    body_inv_mass[bid_B], body_inv_inertia[bid_B], body_flags[bid_B], kinematic_only_immovable
                ):
                    return

        # Retrieve the material properties for this contact
        mu_0 = shape_mu[sid_0]
        mu_1 = shape_mu[sid_1]
        epsilon_0 = shape_restitution[sid_0]
        epsilon_1 = shape_restitution[sid_1]
        mu = wp.static(make_get_mixed_material_pair_property(friction_mix_mode))(mu_0, mu_1)
        epsilon = wp.static(make_get_mixed_material_pair_property(restitution_mix_mode))(epsilon_0, epsilon_1)

        # Store the contact data in the Kamino format
        gapfunc = wp.vec4f(normal[0], normal[1], normal[2], distance)
        q_frame = wp.quat_from_matrix(make_contact_frame_znorm(normal))

        if wp.static(slot_mode == "group"):
            # With contacts sorted by (shape0, shape1), a world's contacts form one contiguous range
            # per global shape0, plus one for its own shapes. Ranges are numbered in source order.
            range_index = shape_globals_below[sid_0]
            if wid_0 < 0 and sid_0 > sid_1:
                range_index += 1
            # A single world has one range, so its contacts keep their source order.
            range_index = wp.min(range_index, num_ranges - 1)
            group = wid * num_ranges + range_index
            contact_group[cid] = group
            # Integer minima do not depend on thread order. The last index is stored negated.
            wp.atomic_min(range_bounds, 2 * group, cid)
            wp.atomic_min(range_bounds, 2 * group + 1, -cid)
            return

        wcid = wp.int32(-1)
        mcid = wp.int32(-1)
        if wp.static(slot_mode == "ranked"):
            wcid = contact_rank[cid]
            mcid = world_model_start[wid] + wcid
            if wcid >= world_max_contacts or mcid >= model_max_contacts:
                mcid = -1
        if wp.static(slot_mode == "atomic"):
            reservation = reserve_contact_capacity(
                model_max_contacts,
                world_max_contacts,
                wid,
                1,
                kamino_model_active,
                kamino_world_active,
                contact_overflow_warning_emitted,
            )
            if reservation[0] != 0:
                wcid = reservation[1]
                mcid = reservation[2]
        if mcid < 0:
            return

        # Store the contact data in the Kamino format if the contact is valid
        kamino_wid[mcid] = wid
        kamino_cid[mcid] = wcid
        kamino_gid_AB[mcid] = wp.vec2i(gid_A, gid_B)
        kamino_bid_AB[mcid] = wp.vec2i(bid_A, bid_B)
        kamino_position_A[mcid] = pos_A
        kamino_position_B[mcid] = pos_B
        kamino_gapfunc[mcid] = gapfunc
        kamino_frame[mcid] = q_frame
        torsional = wp.static(make_get_mixed_material_pair_property(friction_mix_mode))(
            shape_mu_torsional[sid_0], shape_mu_torsional[sid_1]
        )
        rolling = wp.static(make_get_mixed_material_pair_property(friction_mix_mode))(
            shape_mu_rolling[sid_0], shape_mu_rolling[sid_1]
        )
        if wp.static(use_material_pairs):
            pair = resolve_material_pair(material_pair_table, shape_material_id, sid_0, sid_1, wid)
            mu = material_pair_value(pair.mu, mu)
            epsilon = material_pair_value(pair.restitution, epsilon)
            torsional = material_pair_value(pair.mu_torsional, torsional)
            rolling = material_pair_value(pair.mu_rolling, rolling)
        kamino_material[mcid] = wp.vec2f(mu, epsilon)
        kamino_angular_friction[mcid] = wp.vec2f(torsional, rolling)
        kamino_stiffness[mcid] = 0.0
        kamino_damping[mcid] = 0.0
        if newton_stiffness:
            kamino_stiffness[mcid] = newton_stiffness[cid]
            kamino_damping[mcid] = newton_damping[cid]
        kamino_margins[mcid] = wp.vec2f(margin_A, margin_B)
        kamino_key[mcid] = build_pair_key2(wp.uint32(gid_A), wp.uint32(gid_B))

        # Store the contact source index in the remap array if provided
        if kamino_remap:
            kamino_remap[mcid] = cid

        # Optional contact wrench from Newton convention.
        # Newton stores `force[cid]` as the wrench on body0 by body1 at the CoM
        # of body0 in world coordinates. Kamino's `reaction` is the linear
        # force on body B by body A in the local contact frame. The linear
        # part is invariant under reference-point shifts, so we only need to
        # rotate to the local frame and choose the sign based on the swap:
        #   - no-swap (bid_1 >= 0): Newton body0 = Kamino A, sign = -1
        #   - swap   (bid_1 <  0): Newton body0 = Kamino B, sign = +1
        if newton_force:
            f_world = wp.spatial_top(newton_force[cid])
            f_local = wp.quat_rotate(wp.quat_inverse(q_frame), f_world)
            if bid_1 < 0:
                kamino_reaction[mcid] = f_local
            else:
                kamino_reaction[mcid] = -f_local

    # Return the generated kernel function
    return _convert_contacts_newton_to_kamino


# In its own module, without Warp's deterministic mode: the integer scan and sum are already exact.
@wp.kernel(
    enable_backward=False,
    module="unique",
    module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED},
)
def _rank_world_contacts(
    # Inputs:
    num_ranges: wp.int32,
    world_max_contacts: wp.array[wp.int32],
    contact_group: wp.array[wp.int32],
    range_bounds: wp.array[wp.int32],
    # Outputs:
    contact_rank: wp.array[wp.int32],
    world_count: wp.array[wp.int32],
    world_count_clamped: wp.array[wp.int32],
):
    """Rank the accepted contacts of one world. One block of threads per world.

    The block walks the world's source ranges in order, one block width at a time. Each thread
    flags whether its source contact belongs to the range, and an exclusive scan of the flags
    gives each kept contact its world slot. Slots follow ``(range, source index)``.
    """
    wid, lane = wp.tid()
    block_dim = wp.block_dim()
    count = int(0)
    for r in range(num_ranges):
        group = wid * num_ranges + r
        first = range_bounds[2 * group]
        last = -range_bounds[2 * group + 1]
        start = first
        while start <= last:
            i = start + lane
            keep = int(0)
            if i <= last:
                if contact_group[i] == group:
                    keep = 1
            flags = wp.tile(keep)
            rank = wp.untile(wp.tile_scan_exclusive(flags))
            if keep == 1:
                contact_rank[i] = count + rank
            count += wp.tile_extract(wp.tile_sum(flags), 0)
            start += block_dim
    if lane == 0:
        world_count[wid] = count
        world_count_clamped[wid] = wp.min(count, world_max_contacts[wid])


@wp.kernel(enable_backward=False)
def _write_assigned_contact_counts(
    # Inputs:
    model_max_contacts: wp.array[wp.int32],
    world_count: wp.array[wp.int32],
    world_count_clamped: wp.array[wp.int32],
    world_model_start: wp.array[wp.int32],
    # Outputs:
    contact_overflow_warning_emitted: wp.array[wp.int32],
    model_active_contacts: wp.array[wp.int32],
    world_active_contacts: wp.array[wp.int32],
):
    """Write the active contact counts that match the slots of :func:`_rank_world_contacts`."""
    wid = wp.tid()
    model_max = model_max_contacts[0]
    kept = wp.max(wp.min(world_count_clamped[wid], model_max - world_model_start[wid]), 0)
    world_active_contacts[wid] = kept
    if kept < world_count[wid]:
        if wp.atomic_exch(contact_overflow_warning_emitted, 0, 1) == 0:
            if kept < world_count_clamped[wid]:
                _print_model_contact_capacity_warning()
            else:
                _print_world_contact_capacity_warning()
    if wid == world_count.shape[0] - 1:
        model_active_contacts[0] = wp.min(world_model_start[wid] + world_count_clamped[wid], model_max)


@wp.kernel
def _convert_active_contacts_kamino_to_newton(
    # Inputs:
    max_converted_contacts: wp.int32,
    model_active_contacts: wp.array[wp.int32],
    kamino_gid_AB: wp.array[wp.vec2i],
    kamino_position_A: wp.array[wp.vec3f],
    kamino_position_B: wp.array[wp.vec3f],
    kamino_gapfunc: wp.array[wp.vec4f],
    kamino_frame: wp.array[wp.quatf],
    kamino_reaction: wp.array[wp.vec3f],
    kamino_margins: wp.array[wp.vec2f],
    shape_body: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    body_q: wp.array[wp.transformf],
    # Outputs:
    newton_count: wp.array[wp.int32],
    newton_shape0: wp.array[wp.int32],
    newton_shape1: wp.array[wp.int32],
    newton_margin0: wp.array[wp.float32],
    newton_margin1: wp.array[wp.float32],
    newton_point0: wp.array[wp.vec3f],
    newton_point1: wp.array[wp.vec3f],
    newton_offset0: wp.array[wp.vec3f],
    newton_offset1: wp.array[wp.vec3f],
    newton_normal: wp.array[wp.vec3f],
    newton_force: wp.array[wp.spatial_vectorf],
):
    """
    Converts Kamino's active contacts into a freshly-cleared Newton ``Contacts``.

    This version assumes that the output Newton contacts have been cleared and
    repopulates them with currently active Kamino contacts (which may have
    passed additional solver-side filtering). Newton's ``shape0`` is written as
    ``gid_AB[0]`` (Kamino A) and ``shape1`` as ``gid_AB[1]`` (Kamino B), so
    Newton's ``force[cid_out]`` is the wrench on body A by body B at the CoM of
    body A in world coordinates: it is the negation of ``quat_rotate(frame,
    reaction)`` (which is Kamino's force on B by A in world).
    """
    # Retrieve the contact index for this thread
    cid = wp.tid()

    # Determine the total number of contacts to convert, which is the
    # smaller of the number of active contacts and the output capacity.
    num_active = wp.min(model_active_contacts[0], max_converted_contacts)

    # Skip conversion if this contact index exceeds the
    # number of active contacts or the output capacity
    if cid >= num_active:
        if newton_force:
            newton_force[cid] = wp.spatial_vectorf()
        return

    # Retrieve contact-specific data
    gid_01 = kamino_gid_AB[cid]
    r_0 = kamino_position_A[cid]
    r_1 = kamino_position_B[cid]
    gapfunc = kamino_gapfunc[cid]
    margins_01 = kamino_margins[cid]

    # Retrieve the geometry indices for this contact and use
    # them to look up the corresponding shapes and bodies.
    shape_0 = gid_01[0]
    shape_1 = gid_01[1]
    body_0 = shape_body[shape_0]
    body_1 = shape_body[shape_1]
    margin_0 = margins_01[0]
    margin_1 = margins_01[1]

    # Transform the world-space contact positions
    # back to body-local coordinates for Newton.
    X_inv_0 = wp.transform_identity()
    if body_0 >= 0:
        X_inv_0 = wp.transform_inverse(body_q[body_0])
    X_inv_1 = wp.transform_identity()
    if body_1 >= 0:
        X_inv_1 = wp.transform_inverse(body_q[body_1])

    # Increment the number of active contacts in the Newton format
    cid_out = wp.atomic_add(newton_count, 0, 1)

    # Store the converted contact data in the Newton format
    newton_shape0[cid_out] = shape_0
    newton_shape1[cid_out] = shape_1
    newton_normal[cid_out] = wp.vec3f(gapfunc[0], gapfunc[1], gapfunc[2])
    newton_point0[cid_out] = wp.transform_point(X_inv_0, r_0)
    newton_point1[cid_out] = wp.transform_point(X_inv_1, r_1)
    # NOTE: Kamino positions are already surface points, so offsets must not be added to them.
    newton_offset0[cid_out] = wp.vec3f(0.0)
    newton_offset1[cid_out] = wp.vec3f(0.0)
    newton_margin0[cid_out] = margin_0
    newton_margin1[cid_out] = margin_1

    # Optional contact wrench in Newton's convention: wrench on body0 by body1
    # at the CoM of body0 in world. The active path writes body0 = Kamino A,
    # so Newton's force on body0 is the negation of Kamino's "force on B by A".
    if newton_force:
        frame = kamino_frame[cid]
        reaction = kamino_reaction[cid]
        f_0_world = -wp.quat_rotate(frame, reaction)

        # Torque is the moment of the linear force about body0's CoM. There is
        # no intrinsic contact torque, only the moment arm from body0's CoM to
        # the contact point on body0 (which is ``r_0 = position_A`` here).
        if body_0 >= 0:
            r_0_com = wp.transform_point(body_q[body_0], body_com[body_0])
            dr_0_com = r_0 - r_0_com
        else:
            dr_0_com = wp.vec3f(0.0)
        tau_0_world = wp.cross(dr_0_com, f_0_world)

        # Store the converted contact data in the Newton format
        newton_force[cid_out] = wp.spatial_vector(f_0_world, tau_0_world)


@wp.kernel
def _convert_existing_contacts_kamino_to_newton(
    # Inputs:
    max_converted_contacts: wp.int32,
    model_active_contacts: wp.array[wp.int32],
    kamino_gid_AB: wp.array[wp.vec2i],
    kamino_frame: wp.array[wp.quatf],
    kamino_reaction: wp.array[wp.vec3f],
    kamino_remap: wp.array[wp.int32],
    newton_shape0: wp.array[wp.int32],
    newton_point0: wp.array[wp.vec3f],
    newton_offset0: wp.array[wp.vec3f],
    newton_margin0: wp.array[wp.float32],
    shape_margin: wp.array[wp.float32],
    shape_body: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    body_q: wp.array[wp.transformf],
    # Outputs:
    newton_force: wp.array[wp.spatial_vectorf],
):
    """
    Converts Kamino's contact forces back into an existing Newton ``Contacts``.

    This version assumes that geometric contact data has already been populated
    on the Newton side and only updates the per-contact wrench. The mapping
    from Kamino contact indices back to the original Newton contact indices is
    provided via ``kamino_remap``.

    Newton stores ``force[cid]`` as the wrench on Newton's body0 by Newton's
    body1, expressed at the CoM of body0 in world coordinates. Kamino's
    ``reaction`` is the linear force on body B by body A in the local contact
    frame. Whether the swap A<->B occurred at N->K time is recovered by
    comparing the preserved ``newton_shape0[cid_out]`` against ``gid_AB[0]``:

    - no-swap (``newton_shape0[cid_out] == gid_AB[0]``): Newton body0 = Kamino A,
      so ``f_world_on_body0 = -quat_rotate(frame, reaction)``.
    - swap   (``newton_shape0[cid_out] != gid_AB[0]``): Newton body0 = Kamino B,
      so ``f_world_on_body0 = +quat_rotate(frame, reaction)``.

    The torque is the moment of the linear force about Newton's body0 CoM,
    using the surface point reconstructed from the body-local ``newton_point0[cid_out]``
    and its offset, as in :func:`convert_contacts_newton_to_kamino`.
    """
    # Ensure that the remap array is provided for this kernel
    assert kamino_remap, "`kamino_remap` is required for existing contacts to be remapped"
    assert newton_force, "`newton_force` is required for existing contacts to be remapped"

    # Retrieve the contact index for this thread
    cid = wp.tid()

    # Determine the total number of contacts to convert, which is the
    # smaller of the number of active contacts and the output capacity.
    num_active = wp.min(model_active_contacts[0], max_converted_contacts)

    # Retrieve the contact index for the Newton format and ensure that
    # it has a valid mapping to the target Newton contacts container.
    cid_out = kamino_remap[cid]

    # Skip conversion if this contact index exceeds the number of active
    # contacts or it has no mapping to the target Newton contacts container.
    if cid >= num_active or cid_out < 0:
        return

    # Retrieve contact-specific data
    gid_01 = kamino_gid_AB[cid]
    frame = kamino_frame[cid]
    reaction = kamino_reaction[cid]

    # Recover Newton's preserved body0 (which may correspond to either Kamino A
    # or Kamino B if a swap occurred during N->K conversion).
    shape_0_n = newton_shape0[cid_out]
    body_0_n = shape_body[shape_0_n]
    swap = shape_0_n != gid_01[0]

    # Express the contact reaction in world coordinates as the linear force
    # on Newton's body0 by Newton's body1.
    f_0_world = wp.quat_rotate(frame, reaction)
    if not swap:
        # Newton body0 = Kamino A, so the force on body0 is the reaction on A
        # by B, which is the negation of Kamino's stored "force on B by A".
        f_0_world = -f_0_world

    # Torque about Newton's body0 CoM is the moment arm from CoM to the contact
    # point on body0 crossed with the linear force. Use Newton's preserved
    # body-local ``point0`` and offset to obtain the surface point on body0 in world space.
    if body_0_n >= 0:
        X_0 = body_q[body_0_n]
        margin_0 = newton_margin0[cid_out]
        offset_scale0 = safe_div(margin_0 - shape_margin[shape_0_n], margin_0)
        r_pt_world = contact_surface_point(X_0, newton_point0[cid_out], newton_offset0[cid_out] * offset_scale0)
        r_com_world = wp.transform_point(X_0, body_com[body_0_n])
        dr = r_pt_world - r_com_world
    else:
        dr = wp.vec3f(0.0, 0.0, 0.0)
    tau_0_world = wp.cross(dr, f_0_world)

    # Store the converted contact data in the Newton format
    newton_force[cid_out] = wp.spatial_vector(f_0_world, tau_0_world)


@wp.kernel
def _rebase_newton_contacts(
    # Inputs:
    contact_count: wp.array[wp.int32],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    body_q_from: wp.array[wp.transformf],
    body_q_to: wp.array[wp.transformf],
    # Outputs:
    point0: wp.array[wp.vec3f],
    point1: wp.array[wp.vec3f],
    offset0: wp.array[wp.vec3f],
    offset1: wp.array[wp.vec3f],
):
    """Re-expresses body-local contact witnesses from the ``body_q_from`` body frames in the ``body_q_to`` frames."""
    cid = wp.tid()
    if cid >= contact_count[0]:
        return

    # Keep each witness's world position and offset direction fixed
    body_0 = shape_body[shape0[cid]]
    if body_0 >= 0:
        X_0 = wp.transform_inverse(body_q_to[body_0]) * body_q_from[body_0]
        point0[cid] = wp.transform_point(X_0, point0[cid])
        offset0[cid] = wp.transform_vector(X_0, offset0[cid])
    body_1 = shape_body[shape1[cid]]
    if body_1 >= 0:
        X_1 = wp.transform_inverse(body_q_to[body_1]) * body_q_from[body_1]
        point1[cid] = wp.transform_point(X_1, point1[cid])
        offset1[cid] = wp.transform_vector(X_1, offset1[cid])


###
# Conversions - Launchers
###


_INT32_MAX = 2**31 - 1


#: Threads per world in :func:`_rank_world_contacts`.
_CONTACT_RANK_BLOCK_DIM = 256


class _ContactRankScratch:
    """Buffers for the deterministic slot assignment of :func:`convert_contacts_newton_to_kamino`."""

    def __init__(self, capacity: int, num_worlds: int, shape_world: np.ndarray, shape_collides: np.ndarray, device):
        self.device = device
        self.num_worlds = num_worlds
        self.shape_count = shape_world.shape[0]
        is_global = ((shape_world < 0) & shape_collides & (num_worlds > 1)).astype(np.int32)
        # One source range per colliding global shape, plus one for the world's own shapes.
        self.num_ranges = int(is_global.sum()) + 1
        self.shape_globals_below = wp.array(np.cumsum(is_global) - is_global, dtype=wp.int32, device=device)
        self.range_bounds = wp.zeros(2 * num_worlds * self.num_ranges, dtype=wp.int32, device=device)
        self.world_count = wp.zeros(num_worlds, dtype=wp.int32, device=device)
        self.world_count_clamped = wp.zeros(num_worlds, dtype=wp.int32, device=device)
        self.world_model_start = wp.zeros(num_worlds, dtype=wp.int32, device=device)
        # Arrays that captured graphs use, kept allocated after the scratch replaces them.
        self._retained = set()
        self.resize(capacity)

    def resize(self, capacity: int) -> None:
        """Allocate the per-source-contact buffers. Reads nothing back from the device."""
        self.contact_group = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self.contact_rank = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self.capacity = capacity


def prepare_deterministic_contact_slots(model: Model, contacts_out: ContactsKamino, rigid_contact_max: int) -> None:
    """Allocate the buffers that :func:`convert_contacts_newton_to_kamino` needs with ``deterministic=True``.

    Reads model arrays back from the device, so call it outside of CUDA graph capture. Without this
    call, the first deterministic conversion into ``contacts_out`` does the same work.

    Args:
        model: The model the converted contacts belong to.
        contacts_out: The conversion target that keeps the buffers.
        rigid_contact_max: The expected capacity of the Newton contacts that will be converted.
    """
    shape_collides = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    contacts_out._rank_scratch = _ContactRankScratch(
        rigid_contact_max, model.world_count, model.shape_world.numpy(), shape_collides, model.device
    )


def convert_contacts_newton_to_kamino(
    model: Model,
    state: State,
    contacts_in: Contacts,
    contacts_out: ContactsKamino,
    convert_forces: bool = False,
    contact_f: wp.array[wp.spatial_vector] | None = None,
    friction_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "average",
    restitution_mix_mode: Literal["average", "multiply", "max", "min", "geometric_average"] = "min",
    kinematic_only_immovable: bool = False,
    contact_dead_zone: float = 1.0e-6,
    geom_friction_mode: wp.array[wp.int32] | None = None,
    cull_unreachable_contacts: bool = False,
    dt: float | wp.array[wp.float32] = 0.0,
    reach_scale: float = UNREACHABLE_CONTACT_SPEED_SCALE,
    reach_speed: float = UNREACHABLE_CONTACT_SPEED_MARGIN,
    deterministic: bool = False,
):
    """
    Converts Newton's :class:`Contacts` to Kamino's :class:`ContactsKamino` format.

    Kamino's conventions for contact data are:
    - If a contact pair has one static body, that body becomes Kamino A
      (``bid_A == -1``) and the dynamic body becomes Kamino B (``bid_B >= 0``).
      Otherwise A=shape0, B=shape1 (no swap).
    - ``normal`` points from body A to body B.
    - ``reaction`` is the linear force on body B by body A, expressed at the
      contact point on body B in the local contact frame.

    This operation transforms Newton's body-local contact points to world
    coordinates, applies Kamino's A/B conventions and populates the
    :class:`ContactsKamino` fields.

    If ``convert_forces`` is true and ``contact_f`` is given,
    each Newton wrench (on body0 by body1 at the CoM of body0, in world) is
    rotated into the local contact frame and stored as
    :attr:`ContactsKaminoData.reaction`, with a sign chosen by whether the
    A<->B swap occurred. Only the linear part of Newton's wrench is used,
    since the linear force is invariant under reference-point shifts.

    Args:
        model:
            The input :class:`Model` object providing shape and body information
            used to interpret Newton's contact data and populate Kamino's contact data.
        state:
            The input :class:`State` object providing ``body_q`` and ``body_com``
            used to transform contact points from body-local to world coordinates.
        contacts_in:
            The input :class:`Contacts` object containing contact information to be converted.
        contacts_out:
            The output :class:`ContactsKamino` object to populate with the converted contact data.
        convert_forces:
            If ``True``, also convert ``contact_f`` into ``contacts_out.reaction``.
            If ``False`` or ``contact_f`` is ``None``, ``contacts_out.reaction`` is left untouched.
        contact_f:
            Optional Newton contact wrenches indexed like ``contacts_in``, such as
            :attr:`~newton.solvers.SolverBase.Observables.contact_f`.
        friction_mix_mode:
            The mixing mode to use for contact friction. Defaults to `"average"`.
        restitution_mix_mode:
            The mixing mode to use for contact restitution. Defaults to `"min"`.
        kinematic_only_immovable:
            Whether only KINEMATIC bodies are immovable, see
            :func:`is_immovable_for_kamino`. Defaults to ``False``.
        contact_dead_zone:
            Margin-shifted distance [m] up to which a contact counts as touching and is
            not culled; should match ``ConstraintStabilizationConfig.delta``.
        geom_friction_mode:
            Per-geometry :class:`~newton.ShapeFrictionMode` used to remove
            friction components the contact pairs do not enable, or ``None``.
        cull_unreachable_contacts:
            If ``True``, drop the speculative contacts whose gap beyond ``contact_dead_zone`` exceeds
            ``dt * (reach_scale * approach_speed + reach_speed)``, where ``approach_speed`` is the
            normal approach velocity of the contact points at ``state``. Defaults to ``False``.
        dt: The time step [s] used by ``cull_unreachable_contacts``, either uniform or per world.
        reach_scale: The safety factor on the approach velocity of the contact points.
        reach_speed: The approach velocity margin [m/s].
        deterministic:
            If ``True``, output slots do not depend on the order in which GPU threads
            reach the contact counters, so identically ordered ``contacts_in`` give identically ordered
            ``contacts_out``. One block of threads per world ranks that world's contacts with a prefix
            sum. Model slots are grouped by world, and a full world or model keeps its first contacts.
            Expects ``contacts_in`` sorted by ``(shape0, shape1)``, as a :class:`~newton.CollisionPipeline` with
            ``deterministic=wp.DeterministicMode.RUN_TO_RUN`` delivers it; world slots then follow the source index. Other input orders stay correct and
            repeatable but can be slow. Passes over the source contacts twice, and scratch grows with
            ``world_count * (colliding global shape count + 1)``. The first call reads ``model.shape_world`` back from
            the device; call :func:`prepare_deterministic_contact_slots` beforehand if that first call runs
            inside CUDA graph capture. Defaults to ``False``.
    """
    # Skip conversion if there are no contacts to convert or no capacity to store them.
    if contacts_out.model_max_contacts_host == 0 or contacts_in.rigid_contact_max == 0:
        return

    # Ensure that the model, state, contacts_in and
    # contacts_out are all on the same device.
    if (
        contacts_out.device != model.device
        or contacts_out.device != state.body_q.device
        or contacts_out.device != contacts_in.device
    ):
        raise ValueError(
            "All inputs must be on the same device: "
            f"model.device={model.device}, "
            f"state.device={state.body_q.device}, "
            f"contacts_in.device={contacts_in.device}, "
            f"contacts_out.device={contacts_out.device}"
        )

    # Issue warning to the user if the number of contacts to
    # convert exceeds the capacity of the output contacts.
    if contacts_in.rigid_contact_max > contacts_out.model_max_contacts_host:
        logger.warning(
            "Newton `rigid_contact_max` (%d) exceeds Kamino `model_max_contacts_host` (%d); active contacts may be truncated.",
            contacts_in.rigid_contact_max,
            contacts_out.model_max_contacts_host,
        )

    # Skip conversion of contact forces if not requested
    contacts_in_force = contact_f if convert_forces else None

    # Scan every Newton contact slot so saturated worlds cannot prevent later
    # worlds from filling their own capacity. The kernel skips inactive slots
    # and enforces per-world and model limits.
    max_converted_contacts = contacts_in.rigid_contact_max

    # Clear the output contacts to reset the active contact
    # counts and reset contact data to sentinel values.
    contacts_out.clear()

    def launch_conversion(
        slot_mode,
        contact_rank=None,
        world_model_start=None,
        shape_globals_below=None,
        num_ranges=0,
        contact_group=None,
        range_bounds=None,
    ):
        kernel = make_convert_contacts_newton_to_kamino(
            friction_mix_mode=MaterialMixMode.from_string(friction_mix_mode),
            restitution_mix_mode=MaterialMixMode.from_string(restitution_mix_mode),
            kinematic_only_immovable=kinematic_only_immovable,
            cull_unreachable=cull_unreachable_contacts,
            use_material_pairs=model._material_pair_table.keys is not None and model.shape_material_id is not None,
            slot_mode=slot_mode,
        )
        wp.launch(
            kernel=kernel,
            dim=max_converted_contacts,
            inputs=[
                wp.int32(model.world_count),
                contacts_out.model_max_contacts,
                contacts_out.world_max_contacts,
                contacts_out._data._contact_overflow_warning_emitted,
                contacts_in.rigid_contact_count,
                contacts_in.rigid_contact_shape0,
                contacts_in.rigid_contact_shape1,
                contacts_in.rigid_contact_point0,
                contacts_in.rigid_contact_point1,
                contacts_in.rigid_contact_offset0,
                contacts_in.rigid_contact_offset1,
                contacts_in.rigid_contact_normal,
                contacts_in.rigid_contact_margin0,
                contacts_in.rigid_contact_margin1,
                contacts_in_force,
                contacts_in.rigid_contact_stiffness,
                contacts_in.rigid_contact_damping,
                model.shape_margin,
                model.shape_body,
                model.shape_world,
                model.shape_material_mu,
                model._material_pair_table,
                model.shape_material_id,
                model.shape_material_restitution,
                model.shape_material_mu_torsional,
                model.shape_material_mu_rolling,
                state.body_q,
                model.body_inv_mass,
                model.body_inv_inertia,
                model.body_flags,
                contact_dead_zone,
                state.body_qd,
                model.body_com,
                0.0 if isinstance(dt, wp.array) else dt,
                dt if isinstance(dt, wp.array) else None,
                reach_scale,
                reach_speed,
                contact_rank,
                world_model_start,
                shape_globals_below,
                wp.int32(num_ranges),
            ],
            outputs=[
                contacts_out.model_active_contacts,
                contacts_out.world_active_contacts,
                contacts_out.wid,
                contacts_out.cid,
                contacts_out.gid_AB,
                contacts_out.bid_AB,
                contacts_out.position_A,
                contacts_out.position_B,
                contacts_out.gapfunc,
                contacts_out.frame,
                contacts_out.material,
                contacts_out.angular_friction,
                contacts_out.stiffness,
                contacts_out.damping,
                contacts_out.margins,
                contacts_out.key,
                contacts_out.reaction,
                contacts_out.remap,
                contact_group,
                range_bounds,
            ],
            device=model.device,
        )

    if not deterministic:
        launch_conversion("atomic")
        apply_contact_friction_modes(contacts_out, geom_friction_mode)
        return

    num_worlds = model.world_count
    # Pass 1 finds the accepted contacts and each world's source ranges, one block of threads
    # per world ranks that world's contacts, and pass 2 writes each one to the slot of its rank.
    ranks = getattr(contacts_out, "_rank_scratch", None)
    if ranks is None or ranks.num_worlds != num_worlds or ranks.shape_count != model.shape_count:
        prepare_deterministic_contact_slots(model, contacts_out, max_converted_contacts)
        ranks = contacts_out._rank_scratch
    contact_group, contact_rank = ranks.contact_group, ranks.contact_rank
    if ranks.capacity < max_converted_contacts:
        if wp.get_device(model.device).is_capturing:
            # Arrays allocated during graph capture exist only once that graph runs, so the graph
            # gets its own and the scratch keeps the arrays that calls outside the graph can use.
            contact_group = wp.zeros(max_converted_contacts, dtype=wp.int32, device=model.device)
            contact_rank = wp.zeros(max_converted_contacts, dtype=wp.int32, device=model.device)
        else:
            ranks.resize(max(max_converted_contacts, 2 * ranks.capacity))
            contact_group, contact_rank = ranks.contact_group, ranks.contact_rank
    elif wp.get_device(model.device).is_capturing:
        ranks._retained.update((contact_group, contact_rank))
    ranks.range_bounds.fill_(_INT32_MAX)
    launch_conversion(
        "group",
        shape_globals_below=ranks.shape_globals_below,
        num_ranges=ranks.num_ranges,
        contact_group=contact_group,
        range_bounds=ranks.range_bounds,
    )
    wp.launch_tiled(
        _rank_world_contacts,
        dim=num_worlds,
        inputs=[ranks.num_ranges, contacts_out.world_max_contacts, contact_group, ranks.range_bounds],
        outputs=[contact_rank, ranks.world_count, ranks.world_count_clamped],
        block_dim=_CONTACT_RANK_BLOCK_DIM,
        device=model.device,
    )
    wp.utils.array_scan(ranks.world_count_clamped, ranks.world_model_start, inclusive=False)
    wp.launch(
        _write_assigned_contact_counts,
        dim=num_worlds,
        inputs=[
            contacts_out.model_max_contacts,
            ranks.world_count,
            ranks.world_count_clamped,
            ranks.world_model_start,
        ],
        outputs=[
            contacts_out._data._contact_overflow_warning_emitted,
            contacts_out.model_active_contacts,
            contacts_out.world_active_contacts,
        ],
        device=model.device,
    )
    launch_conversion(
        "ranked",
        contact_rank=contact_rank,
        world_model_start=ranks.world_model_start,
        contact_group=contact_group,
    )
    apply_contact_friction_modes(contacts_out, geom_friction_mode)


@wp.kernel(enable_backward=False)
def _apply_contact_friction_modes(
    model_active_contacts: wp.array[wp.int32],
    gid_AB: wp.array[wp.vec2i],
    geom_friction_mode: wp.array[wp.int32],
    material: wp.array[wp.vec2f],
    angular_friction: wp.array[wp.vec2f],
):
    cid = wp.tid()
    if cid >= model_active_contacts[0]:
        return
    gids = gid_AB[cid]
    mode = geom_friction_mode[gids[0]] | geom_friction_mode[gids[1]]
    if (mode & FRICTION_SLIDING_BIT) == 0:
        material[cid] = wp.vec2f(0.0, material[cid][1])
    angular = angular_friction[cid]
    if (mode & FRICTION_TORSIONAL_BIT) == 0:
        angular[0] = 0.0
    if (mode & FRICTION_ROLLING_BIT) == 0:
        angular[1] = 0.0
    angular_friction[cid] = angular


def apply_contact_friction_modes(contacts: ContactsKamino, geom_friction_mode: wp.array[wp.int32] | None) -> None:
    """Remove the friction components that the contacts' geometry pairs do not enable.

    Args:
        contacts: Contacts whose friction coefficients are restricted in place.
        geom_friction_mode: Per-geometry :class:`~newton.ShapeFrictionMode`, or
            ``None`` when every contact keeps all its coefficients.
    """
    if geom_friction_mode is None or contacts.model_max_contacts_host == 0:
        return
    wp.launch(
        _apply_contact_friction_modes,
        dim=contacts.model_max_contacts_host,
        inputs=[contacts.model_active_contacts, contacts.gid_AB, geom_friction_mode],
        outputs=[contacts.material, contacts.angular_friction],
        device=contacts.device,
    )


def convert_contacts_kamino_to_newton(
    model: Model,
    state: State,
    contacts_in: ContactsKamino,
    contacts_out: Contacts,
    clear_output: bool = False,
    convert_forces: bool = False,
    contact_f: wp.array[wp.spatial_vector] | None = None,
) -> None:
    """
    Converts Kamino :class:`ContactsKamino` to Newton's :class:`Contacts` format.

    Newton's conventions for contact data are:

    - ``rigid_contact_normal[cid]`` points from ``shape0`` to ``shape1``.
    - ``contact_f[cid]`` is the wrench applied on Newton's ``body0`` by Newton's
      ``body1``, expressed at the CoM of ``body0`` in world coordinates.

    This function operates in one of two modes selected by ``clear_output``:

    - ``clear_output=True``: the active-contacts path. The output contacts are
      cleared and repopulated from scratch with the currently active Kamino
      contacts; Newton's ``shape0/shape1`` are written to match Kamino's A/B
      ordering. If ``convert_forces`` is true, ``contact_f`` is
      populated as well; otherwise it is left untouched.
    - ``clear_output=False``: the existing-contacts path. The geometric data
      already on ``contacts_out`` is preserved and only the per-contact
      reaction is converted into ``contact_f``. This path requires
      ``contacts_in.remap`` (allocated by setting ``remappable=True`` on the
      :class:`ContactsKamino`) and ``contact_f``, so it is only valid
      with ``convert_forces=True``.

    Args:
        model:
            The input :class:`Model` object providing shape and body information
            used to interpret Kamino's contact data and populate Newton's contact data.
        state:
            The input :class:`State` object providing ``body_q`` and ``body_com``
            used to transform contact points between world and body-local coordinates.
        contacts_in:
            The input :class:`ContactsKamino` object containing contact information to be converted.
        contacts_out:
            The output :class:`Contacts` object to populate with the converted contact data.
        clear_output:
            If ``True``, overwrite ``contacts_out`` from scratch with the active
            contacts in ``contacts_in``. If ``False``, only the per-contact
            reaction is converted and written into ``contact_f`` using
            the preserved ``shape0``/``point0`` and the ``contacts_in.remap``.
        convert_forces:
            If ``True``, converts ``contacts_in.reaction`` into ``contact_f``
            using Newton's wrench convention. Required when ``clear_output=False``;
            with ``clear_output=False`` and ``convert_forces=False`` the call is a no-op.
        contact_f:
            Optional destination for converted contact wrenches, indexed like
            ``contacts_out``, such as :attr:`~newton.solvers.SolverBase.Observables.contact_f`.
            When ``None``, no forces are written.
    """
    # Skip conversion if there are no contacts to convert or no capacity to store them.
    if contacts_in.model_max_contacts_host == 0 or contacts_out.rigid_contact_max == 0:
        return

    # Ensure that the model, state, contacts_in and
    # contacts_out are all on the same device.
    if (
        contacts_out.device != model.device
        or contacts_out.device != state.body_q.device
        or contacts_out.device != contacts_in.device
    ):
        raise ValueError(
            "All inputs must be on the same device: "
            f"model.device={model.device}, "
            f"state.device={state.body_q.device}, "
            f"contacts_in.device={contacts_in.device}, "
            f"contacts_out.device={contacts_out.device}"
        )

    # Only Kamino-generated contacts can be truncated during export.
    if clear_output and contacts_in.model_max_contacts_host > contacts_out.rigid_contact_max:
        logger.warning(
            "Kamino `model_max_contacts_host` (%d) exceeds Newton `rigid_contact_max` (%d); active contacts may be truncated.",
            contacts_in.model_max_contacts_host,
            contacts_out.rigid_contact_max,
        )

    # Skip conversion of contact forces if not requested
    contacts_out_force = contact_f if convert_forces else None

    # Set the maximum number of contacts to convert to the smallest of the
    # number of contacts detected and the maximum capacity of the output contacts.
    # NOTE: To reduce overhead, the total thread count is set to the smallest of the
    # number of contacts detected and the maximum capacity of the output contacts.
    max_converted_contacts = min(contacts_in.model_max_contacts_host, contacts_out.rigid_contact_max)

    # Launch the conversion operations to convert Kamino contacts to Newton's format
    # depending on whether the output contacts are to be re-populated with only active
    # contacts or fill in solver-specific contact attributes for existing contacts.
    if clear_output:
        # Clear the output contacts before conversion
        # NOTE: This is necessary when we want to ensure that the
        # output contacts are populated only with active contacts.
        contacts_out.clear()

        # Launch the kernel to re-populate the output
        # from scratch and only with active contacts.
        wp.launch(
            kernel=_convert_active_contacts_kamino_to_newton,
            dim=max_converted_contacts,
            inputs=[
                wp.int32(max_converted_contacts),
                contacts_in.model_active_contacts,
                contacts_in.gid_AB,
                contacts_in.position_A,
                contacts_in.position_B,
                contacts_in.gapfunc,
                contacts_in.frame,
                contacts_in.reaction,
                contacts_in.margins,
                model.shape_body,
                model.body_com,
                state.body_q,
            ],
            outputs=[
                contacts_out.rigid_contact_count,
                contacts_out.rigid_contact_shape0,
                contacts_out.rigid_contact_shape1,
                contacts_out.rigid_contact_margin0,
                contacts_out.rigid_contact_margin1,
                contacts_out.rigid_contact_point0,
                contacts_out.rigid_contact_point1,
                contacts_out.rigid_contact_offset0,
                contacts_out.rigid_contact_offset1,
                contacts_out.rigid_contact_normal,
                contacts_out_force,
            ],
            device=model.device,
        )
    else:
        # When ``clear_output=False`` we only fill in solver-specific contact
        # attributes (currently the per-contact wrench) on top of pre-populated
        # geometric contact data. If forces are not being converted, there is
        # nothing to do, so this path becomes a no-op.
        if contacts_out_force is None:
            return

        # Conversion of forces on existing contacts requires the
        # ``ContactsKamino.remap`` array so we can recover Newton's original
        # per-contact body0/point0/shape0; without it we cannot determine the
        # destination index or whether an A<->B swap occurred at N->K time.
        if contacts_in.remap is None:
            raise ValueError(
                "`ContactsKamino.remap` is required when `clear_output=False`; "
                "construct `ContactsKamino` with `remappable=True`."
            )

        # Speculative-contact culling (and capacity truncation) can leave active
        # Newton contacts without a matching Kamino contact, so the kernel below
        # never writes their wrench. Zero the rigid force region first so those
        # slots report zero instead of stale prior-frame data.
        contacts_out_force[: contacts_out.rigid_contact_max].zero_()

        # Launch the kernel to fill in solver-specific
        # contact attributes for already populated contacts.
        wp.launch(
            kernel=_convert_existing_contacts_kamino_to_newton,
            dim=max_converted_contacts,
            inputs=[
                wp.int32(max_converted_contacts),
                contacts_in.model_active_contacts,
                contacts_in.gid_AB,
                contacts_in.frame,
                contacts_in.reaction,
                contacts_in.remap,
                contacts_out.rigid_contact_shape0,
                contacts_out.rigid_contact_point0,
                contacts_out.rigid_contact_offset0,
                contacts_out.rigid_contact_margin0,
                model.shape_margin,
                model.shape_body,
                model.body_com,
                state.body_q,
            ],
            outputs=[contacts_out_force],
            device=model.device,
        )


def rebase_contacts_newton(
    model: Model,
    contacts: Contacts,
    body_q_from: wp.array[wp.transformf],
    body_q_to: wp.array[wp.transformf],
) -> None:
    """
    Re-expresses the body-local witnesses of Newton contacts in other body frames.

    Each contact keeps the world-space position of its witness points and the world-space
    direction of its offsets, but expresses them in the ``body_q_to`` frames instead of
    the ``body_q_from`` frames in which they were detected.

    Args:
        model: The model providing ``shape_body``.
        contacts: The Newton contacts to update in place.
        body_q_from: Body poses at which the contacts were detected.
        body_q_to: Body poses in which to express the contacts.
    """
    if contacts.rigid_contact_max == 0:
        return
    wp.launch(
        kernel=_rebase_newton_contacts,
        dim=contacts.rigid_contact_max,
        inputs=[
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            model.shape_body,
            body_q_from,
            body_q_to,
        ],
        outputs=[
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_offset0,
            contacts.rigid_contact_offset1,
        ],
        device=model.device,
    )
